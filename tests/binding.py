"""Run against the installed package with python tests/binding.py."""
import numpy as np
import remi_bake

uv = np.array([[[0,0],[1,0],[1,1]], [[0,0],[1,1],[0,1]]], dtype=np.float32)
positions = np.zeros((2, 3, 3), dtype=np.float32)
positions[:, :, :2] = uv
normals = np.zeros_like(positions)
normals[:, :, 2] = 1
tangents = np.zeros_like(positions)
tangents[:, :, 0] = 1
target = dict(positions=positions, normals=normals, uvs=uv,
              tangents=tangents, tangent_signs=np.ones((2,3), np.float32))
source = dict(positions=positions, normals=normals, uvs=uv, materials=np.zeros(2,np.int32))
img = np.array([[[1,0,0,1],[0,1,0,1]],[[0,0,1,1],[.5,.5,.5,1]]], dtype=np.float32)
progress = []


def bake(obj=source, cb=lambda phase, f: progress.append(f)):
    return remi_bake.bake([obj], target, [{"diffuse": (0, False, False, None)}],
                          [(img, True)], passes=["diffuse"], texture_size=3,
                          auto_cage=True, progress=cb)


result = bake()
assert set(result) == {"diffuse", "report"} and result["report"]["direct"]
assert progress == sorted(progress) and progress[0] == 0 and progress[-1] == 1
pixels = np.frombuffer(result["diffuse"], np.uint8).reshape((3,3,3))
assert pixels[0,0].tolist() == [255,0,0]
assert pixels[2,0].tolist() == [0,0,255]
assert pixels[1,0].tolist() == [188,0,188]  # linear bilinear blend, sRGB output
assert np.max(np.abs(pixels[2,2].astype(int) - 128)) <= 1
for obj in [dict(source, uvs=uv[:,::-1]), dict(source, materials=np.array([0,-1],np.int32)),
            dict(source, positions=positions[:1])]:
    try:
        bake(obj)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid input accepted")


def stop(*args):
    raise InterruptedError("cancel")


try:
    bake(cb=stop)
except InterruptedError:
    pass
else:
    raise AssertionError("Cancelled callback was swallowed")
print("remi-bake Python binding OK")
