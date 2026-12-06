"""Separate-process RGB-D window; keeps macOS GUI work on its main thread."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import numpy as np


def _window_main(frames, stopped):
    import glfw
    from OpenGL import GL

    if not glfw.init():
        stopped.set()
        return
    window = glfw.create_window(1280, 480, "Wrist D435 | RGB (left) | Depth 0.1-2m (right)", None, None)
    if not window:
        stopped.set()
        glfw.terminate()
        return
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    frame = None
    try:
        while not glfw.window_should_close(window) and not stopped.is_set():
            try:
                while True:
                    frame, title = frames.get_nowait()
                    glfw.set_window_title(window, title)
            except queue.Empty:
                pass
            w, h = glfw.get_framebuffer_size(window)
            if frame is not None and w > 0 and h > 0:
                GL.glViewport(0, 0, w, h)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT)
                GL.glWindowPos2i(0, 0)
                GL.glPixelZoom(w / frame.shape[1], h / frame.shape[0])
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                GL.glDrawPixels(
                    frame.shape[1],
                    frame.shape[0],
                    GL.GL_RGB,
                    GL.GL_UNSIGNED_BYTE,
                    np.ascontiguousarray(frame[::-1]),
                )
                glfw.swap_buffers(window)
            glfw.poll_events()
            time.sleep(0.01)
    finally:
        stopped.set()
        glfw.destroy_window(window)
        glfw.terminate()


class CameraPreview:
    def __init__(self):
        context = mp.get_context("spawn")
        self.frames = context.Queue(maxsize=1)
        self.stopped = context.Event()
        self.process = context.Process(
            target=_window_main, args=(self.frames, self.stopped), daemon=True
        )
        self.process.start()

    def is_running(self) -> bool:
        return self.process.is_alive() and not self.stopped.is_set()

    def show(self, rgb: np.ndarray, depth: np.ndarray, title: str) -> None:
        valid = np.isfinite(depth) & (depth > 0)
        gray = (255 * (1 - (np.where(valid, depth, 2.0) - 0.1) / 1.9).clip(0, 1)).astype(np.uint8)
        frame = np.concatenate((rgb, np.repeat(gray[:, :, None], 3, axis=2)), axis=1)
        try:
            self.frames.put_nowait((frame, title))
        except queue.Full:
            pass

    def close(self) -> None:
        self.stopped.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        self.frames.cancel_join_thread()
        self.frames.close()
