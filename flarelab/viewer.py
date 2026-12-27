"""Run the upstream GUI. For virtual displays, adapt the viewer's OpenGL options only."""

import os
import runpy

from .core import ROOT


def configure():
    if (
        os.getenv("FLARE_SHADOW_SIZE") is None
        and os.getenv("GALLIUM_DRIVER") != "softpipe"
    ):
        return
    import genesis as gs
    from genesis.ext.pyrender import light, renderer
    from genesis.options import ViewerOptions

    size = int(os.getenv("FLARE_SHADOW_SIZE", "8192"))
    if size not in {256, 512, 1024, 2048, 4096, 8192}:
        raise ValueError("Shadow texture size must be a power of two from 256 to 8192")
    light.SHADOW_TEX_SZ = renderer.SHADOW_TEX_SZ = size
    refresh = int(os.environ.get("FLARE_VIEW_HZ", "2"))
    if not 1 <= refresh <= 60:
        raise ValueError("Choose a viewer refresh rate from 1 to 60 Hz")
    ViewerOptions.model_fields["refresh_rate"].default = refresh
    ViewerOptions.model_rebuild(force=True)
    print("Viewer shadow texture", size, "refresh Hz", refresh, flush=True)
    if os.getenv("GALLIUM_DRIVER") == "softpipe":
        # Mesa softpipe lacks 4x MSAA. This only affects --record's offscreen framebuffer.
        def single_sample(target, samples, fmt, width, height):
            return renderer.glRenderbufferStorage(target, fmt, width, height)

        renderer.glRenderbufferStorageMultisample = single_sample
        add = gs.Scene.add_camera

        def camera(self, *args, **kwargs):
            # Keep the Genesis viewer. Do not open an additional OpenCV window in Xvfb.
            kwargs["GUI"] = False
            return add(self, *args, **kwargs)

        gs.Scene.add_camera = camera


if __name__ == "__main__":
    configure()
    runpy.run_path(str(ROOT / "waypoint_passing_eval.py"), run_name="__main__")
