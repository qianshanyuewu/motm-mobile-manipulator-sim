"""Check the two MJCF entry points and measure the static pose with MuJoCo."""
from pathlib import Path

import mujoco as mj
import numpy as np


def inspect(path):
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert model.nq == 14 and data.ncon == 0
    assert np.all(data.qpos >= model.jnt_range[:, 0])
    assert np.all(data.qpos <= model.jnt_range[:, 1])
    assert model.body('beidou_satellite_model').parentid[0] == model.body('carrier_wrist_3_link').id

    def group(prefix):
        return [i for i in range(model.ngeom) if model.geom_group[i] == 3
                and model.geom(i).name.startswith(prefix)]

    def nearest(a, b):
        dist, i, j = min((mj.mj_geomDistance(model, data, i, j, 3., None), i, j)
                         for i in group(a) for j in group(b))
        assert dist > 0
        print(f'  {model.geom(i).name} / {model.geom(j).name}    {1000*dist:.2f} mm')

    print(path.name)
    nearest("capture_", ("bus_", "top_", "stand_", "dome_", "wing_"))
    nearest("capture_", "wing_")
    nearest("capture_", "carrier_")
    print("  Satellite center (m)", data.site('sat_center').xpos.round(5))
    for _ in range(50):
        mj.mj_step(model, data, nstep=100)
        assert data.ncon == 0
        np.testing.assert_allclose(data.qpos, model.qpos0, rtol=0, atol=1e-10)
    print(f'  t = {data.time:.1f} s, contacts = {data.ncon}, max drift = '
          f'{np.max(np.abs(data.qpos-model.qpos0)):.2g} rad')
    return np.concatenate((data.xpos.ravel(), data.xmat.ravel(), data.cam_xpos.ravel(),
                           data.cam_xmat.ravel()))


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    np.testing.assert_allclose(inspect(base/'scene.xml'), inspect(base/'daylight.xml'),
                               rtol=0, atol=1e-10)
    print("Poses and cameras match.")
