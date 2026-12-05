from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class PlotArtifact:
    name: str
    data: bytes
    media_type: str = "image/png"


class VisionAnalyzer(Protocol):
    def analyze(self, image: PlotArtifact, tool_output: str) -> str: ...


class OpenAIVisionAnalyzer:
    """Explicit OpenAI-compatible VLM adapter for plot review."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key)

    def analyze(self, image: PlotArtifact, tool_output: str) -> str:
        image_data = base64.b64encode(image.data).decode("ascii")
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=700,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Analyze this generated plot. First provide concise "
                                "alt text describing what is visible, including the "
                                "chart type, axes, legend, and apparent pattern. Then "
                                "suggest concrete improvements to readability, "
                                "aesthetics, and information richness. Do not infer "
                                "values that are not legible. Related tool output:\n"
                                f"{tool_output[:4000]}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image.media_type};base64,{image_data}"
                            },
                        },
                    ],
                }
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Vision model returned an empty plot analysis")
        return content


class ToolOutputHandler:
    def __init__(
        self,
        vision_analyzer: VisionAnalyzer | None = None,
        max_images: int = 4,
        max_image_bytes: int = 10 * 1024 * 1024,
    ):
        if max_images < 1:
            raise ValueError("max_images must be positive")
        if max_image_bytes < 1:
            raise ValueError("max_image_bytes must be positive")
        self.vision_analyzer = vision_analyzer
        self.max_images = max_images
        self.max_image_bytes = max_image_bytes

    def process(self, tool_output: str, images: Sequence[PlotArtifact]) -> str:
        if not images:
            return tool_output

        output = [tool_output] if tool_output else []
        for image in images[: self.max_images]:
            output.append(f"Generated visual: {image.name}")
            if len(image.data) > self.max_image_bytes:
                output.append(
                    f"Vision analysis skipped: image exceeds "
                    f"{self.max_image_bytes} bytes."
                )
            elif self.vision_analyzer is None:
                output.append(
                    "Vision analysis was not run; configure a VisionAnalyzer to "
                    "analyze this image. The image was not sent to any provider."
                )
            else:
                try:
                    analysis = self.vision_analyzer.analyze(image, tool_output[:4000])
                except Exception as exc:
                    output.append(
                        f"Vision analysis failed for {image.name}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                else:
                    output.append(f"Vision analysis:\n{analysis}")

        if len(images) > self.max_images:
            output.append(
                f"Vision analysis skipped for {len(images) - self.max_images} "
                "additional image(s) due to the configured image limit."
            )
        return "\n\n".join(part for part in output if part)
