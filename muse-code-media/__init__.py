"""Muse Code subscription media and perception companion plugin for Hermes Agent.

Registers native Hermes image generation (``muse-image-2.0`` / ``1.0``),
video generation (``muse-video-2.0``), and transcription
(``muse-voice-transcribe-1.0``) providers under ``muse-code``, plus tools for
3D AssetGen (``assetgen-nano-1.0``), SAM 3.1 (``sam-3.1``), and Realtime Voice
WebSocket probing (``muse-realtime-voice-1.0`` / ``muse-voice-transcribe-1.0``).

All backends share ``$HERMES_HOME/muse-code-sub.json`` with the root
``muse-code-subscription`` model-provider plugin. Probe-safe: no network I/O
or background threads start on import or during ``register(ctx)``.
"""

from __future__ import annotations

if __package__:
    from .media_providers import (
        _HAS_IMAGE_GEN,
        _HAS_TRANSCRIPTION,
        _HAS_VIDEO_GEN,
        MuseCodeImageGenProvider,
        MuseCodeTranscriptionProvider,
        MuseCodeVideoGenProvider,
    )
    from .media_tools import (
        ASSETGEN_3D_SCHEMA,
        REALTIME_VOICE_PROBE_SCHEMA,
        SAM_SEGMENT_SCHEMA,
        VIDEO_FETCH_SCHEMA,
        check_muse_code_available,
        handle_assetgen_3d,
        handle_realtime_voice_probe,
        handle_sam_segment,
        handle_video_fetch,
    )
else:
    from media_providers import (
        _HAS_IMAGE_GEN,
        _HAS_TRANSCRIPTION,
        _HAS_VIDEO_GEN,
        MuseCodeImageGenProvider,
        MuseCodeTranscriptionProvider,
        MuseCodeVideoGenProvider,
    )
    from media_tools import (
        ASSETGEN_3D_SCHEMA,
        REALTIME_VOICE_PROBE_SCHEMA,
        SAM_SEGMENT_SCHEMA,
        VIDEO_FETCH_SCHEMA,
        check_muse_code_available,
        handle_assetgen_3d,
        handle_realtime_voice_probe,
        handle_sam_segment,
        handle_video_fetch,
    )


def register(ctx) -> None:
    """Register Muse Code media providers and tools without performing I/O."""
    if ctx is None:
        return

    if _HAS_IMAGE_GEN and callable(getattr(ctx, "register_image_gen_provider", None)):
        ctx.register_image_gen_provider(MuseCodeImageGenProvider())

    if _HAS_VIDEO_GEN and callable(getattr(ctx, "register_video_gen_provider", None)):
        ctx.register_video_gen_provider(MuseCodeVideoGenProvider())

    if _HAS_TRANSCRIPTION and callable(getattr(ctx, "register_transcription_provider", None)):
        ctx.register_transcription_provider(MuseCodeTranscriptionProvider())

    if callable(getattr(ctx, "register_tool", None)):
        for name, schema, handler in (
            ("muse_assetgen_3d", ASSETGEN_3D_SCHEMA, handle_assetgen_3d),
            ("muse_sam_segment", SAM_SEGMENT_SCHEMA, handle_sam_segment),
            ("muse_video_fetch", VIDEO_FETCH_SCHEMA, handle_video_fetch),
            (
                "muse_realtime_voice_probe",
                REALTIME_VOICE_PROBE_SCHEMA,
                handle_realtime_voice_probe,
            ),
        ):
            ctx.register_tool(
                name=name,
                toolset="muse_code",
                schema=schema,
                handler=handler,
                check_fn=check_muse_code_available,
                requires_env=[],
                is_async=False,
            )
