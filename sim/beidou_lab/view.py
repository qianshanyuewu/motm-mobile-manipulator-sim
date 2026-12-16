"""Static MuJoCo viewer. Camera and lighting changes leave the reference pose intact."""
from pathlib import Path
import math
import sys

import glfw
import mujoco as mj
import numpy as np

BASE = Path(__file__).resolve().parent
FILES = ("scene.xml", "daylight.xml")
SHOTS = ("photo", "overview", "detail", "side")
LABELS = ("参考机位", "双臂全景", "夹爪特写", "侧面近景")


class LabViewer:
    def __init__(self, window):
        self.window = window
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.ctx = None
        self.previous = None
        self.load(0)
        self.shot(0)
        glfw.set_key_callback(window, self.key)
        glfw.set_scroll_callback(window, self.wheel)
        glfw.set_mouse_button_callback(window, self.button)
        glfw.set_cursor_pos_callback(window, self.drag)

    def load(self, idx):
        self.light = idx
        if self.ctx is not None:
            self.ctx.free()
        self.m = mj.MjModel.from_xml_path(str(BASE / FILES[idx]))
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)
        self.scene = mj.MjvScene(self.m, maxgeom=3000)
        self.ctx = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_150)
        if hasattr(self, 'index'):
            self.m.vis.global_.fovy = self.fov
            self.title()

    def title(self):
        label = LABELS[self.index] if self.index >= 0 else '自由视角'
        style = ('太空光照', '实验室日光')[self.light]
        glfw.set_window_title(self.window,
            f'北斗卫星  ·  {style}  /  {label}      1–4 机位    L 光照    拖动旋转    滚轮缩放    R 复位')

    def shot(self, idx):
        # A free camera with the original pose allows an immediate orbit without jumping.
        i = self.m.camera(SHOTS[idx]).id
        eye = self.d.cam_xpos[i]
        direction = -self.d.cam_xmat[i].reshape(3, 3)[:, 2]
        focus = self.d.site('sat_center').xpos.copy()
        if idx == 1:
            focus[2] = .83
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.distance = np.dot(focus-eye, direction)
        self.cam.lookat[:] = eye + direction*self.cam.distance
        self.cam.azimuth = math.degrees(math.atan2(direction[1], direction[0]))
        self.cam.elevation = math.degrees(math.asin(direction[2]))
        self.fov = self.m.vis.global_.fovy = float(self.m.cam_fovy[i])
        self.index = idx
        self.title()

    def key(self, window, key, code, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif glfw.KEY_1 <= key <= glfw.KEY_4:
            self.shot(key-glfw.KEY_1)
        elif key in (glfw.KEY_R, glfw.KEY_HOME):
            self.shot(0)
        elif key in (glfw.KEY_L, glfw.KEY_SPACE):
            self.load(1-self.light)

    def wheel(self, window, x, y):
        self.cam.distance = np.clip(self.cam.distance*math.exp(-.078*np.clip(y,-12,12)), .16, 4.15)
        self.index = -1
        self.title()

    def button(self, window, button, action, mods):
        self.previous = glfw.get_cursor_pos(window) if action == glfw.PRESS else None

    def drag(self, window, x, y):
        if self.previous is None:
            return
        dx, dy = x - self.previous[0], y - self.previous[1]
        self.previous = x, y
        h = max(1, glfw.get_window_size(window)[1])
        pan = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT)
               or glfw.get_key(window, glfw.KEY_LEFT_SHIFT)
               or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT))
        action = mj.mjtMouse.mjMOUSE_MOVE_V if pan else mj.mjtMouse.mjMOUSE_ROTATE_V
        mj.mjv_moveCamera(self.m, action, dx/h, dy/h, self.cam)
        if self.index >= 0:
            self.index = -1
            self.title()

    def draw(self, check=False):
        w, h = glfw.get_framebuffer_size(self.window)
        if min(w, h) < 1:
            return
        view = mj.MjrRect(0, 0, w, h)
        mj.mjv_updateScene(self.m, self.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene)
        mj.mjr_render(view, self.scene, self.ctx)
        if check:
            pixels = np.empty((h, w, 3), dtype=np.uint8)
            mj.mjr_readPixels(pixels, None, view, self.ctx)
            assert pixels.std() > 10 and self.d.ncon == 0
            if self.index >= 0:
                i = self.m.camera(SHOTS[self.index]).id
                mid = (self.scene.camera[0].pos + self.scene.camera[1].pos)*.5
                np.testing.assert_allclose(mid, self.d.cam_xpos[i], atol=1e-5)
                np.testing.assert_allclose(self.scene.camera[0].forward,
                    -self.d.cam_xmat[i].reshape(3, 3)[:, 2], atol=1e-5)
        glfw.swap_buffers(self.window)


def main(check=False):
    if not glfw.init():
        raise RuntimeError('GLFW 初始化失败')
    window = viewer = None
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE if check else glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 4)
        width = 640 if check else 1248
        window = glfw.create_window(width, width*9//16, 'Beidou Lab', None, None)
        if not window:
            raise RuntimeError('无法创建 OpenGL 窗口')
        glfw.set_window_aspect_ratio(window, 16, 9)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        viewer = LabViewer(window)
        if check:
            for light in range(2):
                for idx in range(4):
                    viewer.key(window, glfw.KEY_1+idx, 0, glfw.PRESS, 0)
                    viewer.draw(True)
                viewer.wheel(window, 0, 1)
                viewer.previous = (50, 50)
                viewer.drag(window, 52, 53)
                viewer.draw(True)
                viewer.key(window, glfw.KEY_L, 0, glfw.PRESS, 0)
            print('MuJoCo', mj.__version__, '两套灯光和四个机位均通过检查')
        else:
            while not glfw.window_should_close(window):
                viewer.draw()
                glfw.wait_events_timeout(.35)
    finally:
        if viewer is not None:
            viewer.ctx.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


if __name__ == '__main__':
    main('--check' in sys.argv)
