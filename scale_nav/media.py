"""In-process 4 Hz RGB video I/O, avoiding a subprocess fork after JAX starts."""

from contextlib import contextmanager

import av


@contextmanager
def writer(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=4)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "10", "threads": "2"}
        shape = None

        def append(rgb):
            nonlocal shape
            if shape is None:
                shape = rgb.shape
                stream.height, stream.width = shape[:2]
            if rgb.shape != shape or rgb.dtype.name != "uint8" or rgb.shape[-1] != 3:
                raise ValueError("Expected fixed-size uint8 RGB frames")
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        yield append
        if shape is None:
            raise ValueError("Empty recording")
        for packet in stream.encode():
            container.mux(packet)


def check_video(path, n, fps):
    with av.open(str(path)) as source:
        video = source.streams.video[0]
        if (video.width, video.height) != (512, 288) or video.average_rate != fps:
            raise ValueError(f"Wrong camera format: {path}")
        if sum(1 for _ in source.decode(video)) != n:
            raise ValueError(f"Frame mismatch: {path}")
