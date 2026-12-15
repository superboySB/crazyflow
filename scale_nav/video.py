"""Render the rollout map after capturing each policy input."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rollout import xz


class Video:
    def __init__(self, writer, mesh, goal, instruction):
        self.writer = writer
        self.goal = goal
        self.instruction = instruction
        self.base = Image.new("RGB", (800, 336), "#0c1723")
        self.font = ImageFont.load_default(size=16)
        corners = np.array(mesh.area.bounds).reshape(2, 2)
        self.center = corners.mean(0)
        self.scale = 255 / np.ptp(corners, axis=0).max()
        draw = ImageDraw.Draw(self.base)
        for part in mesh.islands:
            draw.polygon([self.px(p) for p in part.exterior.coords], fill="#304352")
            for hole in part.interiors:
                draw.polygon([self.px(p) for p in hole.coords], fill="#0c1723")
        draw.circle(self.px(goal), 6, fill="#ffd34d")
        from textwrap import wrap

        for i, line in enumerate(wrap(instruction, width=88)[:2]):
            draw.text((12, 294 + 20 * i), line, font=self.font, fill="white")

    def px(self, p):
        return tuple((np.array(p) - self.center) * self.scale + [656, 144])

    def __call__(self, rgb, poses, reason, elapsed):
        out = self.base.copy()
        out.paste(Image.fromarray(rgb), (0, 0))
        draw = ImageDraw.Draw(out)
        path = [self.px(xz(p)) for p in poses]
        draw.line(path, fill="#53dfd1", width=3)
        draw.circle(path[0], 4, fill="white")
        draw.circle(path[-1], 5, fill="#53dfd1")
        draw.text(
            (522, 8),
            f"{elapsed:.2f} s   {reason or ''}",
            font=self.font,
            fill="white",
        )
        self.writer(np.asarray(out))
