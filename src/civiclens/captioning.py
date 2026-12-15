"""Local BLIP image captioning adapter."""

from __future__ import annotations


class BlipCaptioner:
    """Generate a short caption with a locally cached BLIP checkpoint."""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base") -> None:
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as error:
            raise RuntimeError("Install the declared torch and transformers dependencies for photo captioning.") from error

        self._torch = torch
        self.model_name = model_name
        self._processor = AutoProcessor.from_pretrained(model_name)
        self._model = AutoModelForMultimodalLM.from_pretrained(model_name)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)
        self._model.eval()

    def caption(self, image) -> str:
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {name: tensor.to(self._device) for name, tensor in inputs.items()}
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=40)
        caption = self._processor.batch_decode(output, skip_special_tokens=True)[0].strip()
        if not caption:
            raise RuntimeError("Caption model returned an empty caption.")
        return caption
