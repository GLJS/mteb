from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from open_clip.audio.naflex_audio import AudioNaFlexPatchify
    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput, TextInput


def _fold_all_caps(text: str) -> str:
    """Lowercase text written entirely in capitals (three or more words), as the model card recommends.

    The tokenizer is case-sensitive and the training captions use sentence case, so all-caps text (e.g. some
    speech transcripts) splits into rare pieces. An uncased script with a Latin acronym (Korean, Persian, ...)
    is also `isupper()`, so text is folded only if most of its letters belong to a cased script.
    https://huggingface.co/laion/clap2-large-audioxl-s1B#input-notes
    """
    if not (text.isupper() and len(text.split()) >= 3):
        return text
    letters = [c for c in text if c.isalpha()]
    cased = sum(c.isupper() or c.islower() for c in letters)
    return text.lower() if cased * 2 >= len(letters) else text


class _CLAP2AudioCollator(AudioCollator):
    """Decodes only the audio the token cap keeps, resamples like `AudioCollator`, then runs OpenCLIP's log-mel
    patchify and pads the batch, so this CPU work runs in the DataLoader workers. The padding is masked by
    `patch_valid`: each clip embeds as if alone.
    """

    def __init__(self, transform: AudioNaFlexPatchify, sampling_rate: int):
        super().__init__(target_sampling_rate=sampling_rate)
        self.transform = transform
        cfg = transform.cfg
        kept_frames = (
            transform.max_audio_tokens
            // (cfg.n_mels // cfg.patch_freq)
            * cfg.patch_time
        )
        # plus 1 s, so the resampler and the STFT window see the same samples as with the whole clip
        self.max_seconds = kept_frames * cfg.hop_size / cfg.sample_rate + 1.0

    def __call__(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        for row in inputs:
            audio = row["audio"]
            if isinstance(audio, dict):  # tasks that hand over decoded audio
                keep = int(self.max_seconds * audio["sampling_rate"])
                row["audio"] = {
                    "array": np.asarray(audio["array"])[..., :keep],
                    "sampling_rate": audio["sampling_rate"],
                }
                continue
            samples = audio.get_samples_played_in_range(0, self.max_seconds)
            # mono as `datasets` decodes it: the mean over channels
            row["audio"] = {
                "array": np.mean(samples.data.numpy(), axis=0),
                "sampling_rate": samples.sample_rate,
            }
        clips = [
            self.transform(
                (torch.as_tensor(audio["array"]).float(), audio["sampling_rate"])
            )
            for audio in super().__call__(inputs)["audio"]
        ]
        return {
            key: pad_sequence([clip[key] for clip in clips], batch_first=True)
            for key in clips[0]
        }


class CLAP2Wrapper(AbsEncoder):
    """CLAP2 audio-text models, loaded with OpenCLIP.

    Audio is cut to the model's `audio_seq_len` (the first 30 s, the longest training clip) and its embeddings are
    returned as OpenCLIP's `encode_audio` gives them, without normalisation, as in the paper's evaluation.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        **kwargs: Any,
    ):
        import open_clip
        import torch
        from huggingface_hub import snapshot_download

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # OpenCLIP's hf-hub: loader takes no revision, so the pinned snapshot is loaded as a local directory
        path = snapshot_download(
            model_name, revision=revision, allow_patterns=["open_clip_*"]
        )
        self.model, transform_factory = open_clip.create_model_from_pretrained(
            f"local-dir:{path}", device=device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(f"local-dir:{path}")
        self.device = device
        self.sampling_rate = self.model.audio.cfg.sample_rate
        self.transform = transform_factory(
            max_seq_len=self.model.audio.cfg.audio_seq_len
        )

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import torch

        inputs.collate_fn = _CLAP2AudioCollator(self.transform, self.sampling_rate)
        embeddings = []
        for batch in tqdm(inputs, disable=not show_progress_bar, desc="Audio batches"):
            features = {key: value.to(self.device) for key, value in batch.items()}
            with torch.inference_mode():
                embeddings.append(
                    self.model.encode_audio(features).float().cpu().numpy()
                )
        return np.concatenate(embeddings)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import torch

        embeddings = []
        for batch in tqdm(inputs, disable=not show_progress_bar, desc="Text batches"):
            tokens = self.tokenizer([_fold_all_caps(text) for text in batch["text"]])
            with torch.inference_mode():
                embeddings.append(
                    self.model.encode_text(tokens.to(self.device)).float().cpu().numpy()
                )
        return np.concatenate(embeddings)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        features = inputs.dataset.features
        if ("audio" in features) == ("text" in features):
            raise ValueError(
                "CLAP2 embeds inputs that hold exactly one of audio and text."
            )
        if "audio" in features:
            return self.get_audio_embeddings(inputs, **kwargs)
        return self.get_text_embeddings(inputs, **kwargs)


_CLAP2_CITATION = """@misc{wijngaard2026laionaudioxlwebscalecorpusscaling,
  archiveprefix = {arXiv},
  author = {Gijs Wijngaard and Felix Förster and Ross Wightman and Marianna Nezhurina and Christoph Schuhmann and Jenia Jitsev and A. Sophia Koepke},
  eprint = {2611.11592},
  primaryclass = {cs.SD},
  title = {LAION-Audio-XL: A Web-Scale Corpus and Scaling Studies for Contrastive Language-Audio Pretraining},
  url = {https://arxiv.org/abs/2611.11592},
  year = {2026},
}"""

_CLAP2_COMMON = dict(
    loader=CLAP2Wrapper,
    languages=["eng-Latn"],
    release_date="2026-11-05",
    modalities=["audio", "text"],
    max_tokens=256,  # text context length
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch"],
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    citation=_CLAP2_CITATION,
    contacts=["GLJS", "Spatenfe"],
    extra_requirements_groups=["clap2"],
)

# n_parameters counts both towers; n_embedding_parameters is the text token embedding (50,260 x width)
clap2_xxs = ModelMeta(
    name="laion/clap2-xxs-audioxl-s1B",
    revision="8ffad49f4134b11df3d80c21aceb556f3dfcc511",
    n_parameters=27_293_041,
    n_embedding_parameters=11_258_240,
    memory_usage_mb=104,
    embed_dim=224,
    reference="https://huggingface.co/laion/clap2-xxs-audioxl-s1B",
    **_CLAP2_COMMON,
)

clap2_xs = ModelMeta(
    name="laion/clap2-xs-audioxl-s1B",
    revision="4ad2cb10836cd578febbad6a304408dba081a3c6",
    n_parameters=48_307_585,
    n_embedding_parameters=16_083_200,
    memory_usage_mb=184,
    embed_dim=320,
    reference="https://huggingface.co/laion/clap2-xs-audioxl-s1B",
    **_CLAP2_COMMON,
)

clap2_small = ModelMeta(
    name="laion/clap2-small-audioxl-s1B",
    revision="56bdd36775531b9b22ee7681437da32830bb50dd",
    n_parameters=103_896_961,
    n_embedding_parameters=25_733_120,
    memory_usage_mb=396,
    embed_dim=512,
    reference="https://huggingface.co/laion/clap2-small-audioxl-s1B",
    **_CLAP2_COMMON,
)

clap2_medium = ModelMeta(
    name="laion/clap2-medium-audioxl-s1B",
    revision="8e299e83c08a291711490105e82a345abadb5cdb",
    n_parameters=152_766_657,
    n_embedding_parameters=32_166_400,
    memory_usage_mb=583,
    embed_dim=640,
    reference="https://huggingface.co/laion/clap2-medium-audioxl-s1B",
    **_CLAP2_COMMON,
)

clap2_large = ModelMeta(
    name="laion/clap2-large-audioxl-s1B",
    revision="1fc47b9ed155a3da812a4976b07ae83ce0d26183",
    n_parameters=340_073_857,
    n_embedding_parameters=48_249_600,
    memory_usage_mb=1297,
    embed_dim=960,
    reference="https://huggingface.co/laion/clap2-large-audioxl-s1B",
    **_CLAP2_COMMON,
)
