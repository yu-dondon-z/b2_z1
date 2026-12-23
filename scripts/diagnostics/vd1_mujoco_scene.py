"""Offline road functions from rl_sar_b2_z1/scripts/vd1_mujoco_scene.py."""

import xml.etree.ElementTree as ET
import numpy as np

ROAD_HALF_WIDTH_M = 3.0
TAPE_VISUAL_HALF_WIDTH_M = 50.0


def _fmt(values):
    return " ".join("%.12g" % value for value in values)


def vd22_tape_profile(curvature_max, seed=None):
    """Four alternating C2 lateral excursions after a 2 m straight lead-in."""
    if not 0 <= curvature_max <= .50:
        raise ValueError('VD22 peak curvature must be in [0,.50]')
    seed = int(np.random.SeedSequence().entropy) if seed is None else seed
    peaks = np.random.default_rng(seed).uniform(min(.20, curvature_max), curvature_max, 4)
    x = np.linspace(2., 26., 4801)
    segment = np.minimum(((x - 2.) / 6.).astype(int), 3)
    k = np.pi / 6.
    # At each midpoint y'=0 and |y''|=3*k²*A, the absolute curvature maximum.
    y = (-1.)**segment * peaks[segment] / (3*k*k) * np.sin(k*(x-2.-6.*segment))**3
    y[::1200] = 0.
    return np.vstack(([-2., 0.], np.column_stack((x, y)))), dict(
        seed=str(seed), straight_lead_m=2., segment_x_length_m=6., peak_abs_curvatures_per_m=peaks.tolist())


def _add_tape_road(asset, world, curvature_max, cache, stations=None):
    """Paint a 2 cm black stripe into a flat road's texture, with no tape geom.

    The central texture covers the complete bend at ~3 mm/pixel. Separate
    straight end textures avoid stretching that resolution across 190 metres.
    All visual slabs have their top at z=0; one invisible plane supplies every
    ground contact. The line never changes optical depth or collision height.
    """
    import cv2

    if stations is None:
        raise ValueError("VD25 expects explicit road stations")
    height = 2048
    for name, lower, upper, width in (('curve', -2., 26., 8192), ('straight', -95., -2., 16)):
        x = lower+(np.arange(width)+.5)*(upper-lower)/width
        center_y = np.interp(x, stations[:, 0], stations[:, 1])
        dy = 2*ROAD_HALF_WIDTH_M/height
        center_row = (ROAD_HALF_WIDTH_M-center_y)/dy-.5
        image = np.full((height, width), 107, dtype=np.uint8)
        columns = np.arange(width)
        # Pixel coverage keeps the 2 cm width without jagged subpixel edges.
        for offset in range(-5, 7):
            rows = np.floor(center_row).astype(int)+offset
            coverage = np.clip(.5+.01/dy-np.abs(rows-center_row), 0., 1.)
            valid = (rows >= 0) & (rows < height)
            image[rows[valid], columns[valid]] = np.rint(107-106*coverage[valid]).astype(np.uint8)
        path = cache/('black_tape_'+name+'.png')
        if not cv2.imwrite(str(path), image):
            raise OSError('Cannot write road tape texture: '+str(path))
        ET.SubElement(asset, 'texture', name='tape_'+name, type='2d', file=str(path))
        ET.SubElement(asset, 'material', name='tape_'+name, texture='tape_'+name,
                      texuniform='false', texrepeat='1 1', specular='0', reflectance='0')
    ET.SubElement(world, 'geom', name='tape_ground_contact', type='plane', size='100 100 .1',
                  pos='0 0 0', rgba='0 0 0 0', group='3', contype='1', conaffinity='2',
                  friction='1 .005 .0001', condim='3', solref='.005 1', mass='0')
    for name, lower, upper, texture in (('start', -95., -2., 'straight'),
                                       ('bend', -2., 26., 'curve'),
                                       ('end', 26., 95., 'straight')):
        ET.SubElement(world, 'geom', name='tape_road_'+name, type='box',
                      pos=_fmt(((lower+upper)/2, 0., -.025)),
                      size=_fmt(((upper-lower)/2, ROAD_HALF_WIDTH_M, .025)),
                      material='tape_'+texture, group='2', contype='0', conaffinity='0', mass='0')
    # Use the same texture colour pipeline as the central road. A bare rgba
    # material has a different rendered brightness under the scene lighting.
    gray_path = cache/'tape_ground_gray.png'
    if not cv2.imwrite(str(gray_path), np.full((1, 1), 107, dtype=np.uint8)):
        raise OSError('Cannot write plain ground texture: '+str(gray_path))
    ET.SubElement(asset, 'texture', name='tape_ground_gray', type='2d', file=str(gray_path))
    ET.SubElement(asset, 'material', name='tape_ground_gray', texture='tape_ground_gray',
                  texuniform='false', texrepeat='1 1', specular='0', reflectance='0')
    # Add adjacent slabs instead of stretching the tape texture over 100 m.
    # Their tops and colour match the central strip exactly; no overlap or lip.
    side_half_width = (TAPE_VISUAL_HALF_WIDTH_M-ROAD_HALF_WIDTH_M)/2
    side_center = (TAPE_VISUAL_HALF_WIDTH_M+ROAD_HALF_WIDTH_M)/2
    for side in (-1, 1):
        ET.SubElement(world, 'geom', name='tape_ground_outer_%d' % side, type='box',
                      pos=_fmt((0., side*side_center, -.025)),
                      size=_fmt((95., side_half_width, .025)), material='tape_ground_gray',
                      group='2', contype='0', conaffinity='0', mass='0')
