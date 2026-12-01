from dataclasses import dataclass

from tidy3d import C_0


@dataclass
class ConfigSim:
    wavelength = 1.55
    freq0 = C_0 / wavelength
    fwidth = freq0 / 10
    run_time = 10 / fwidth

    eps = (1., 1.53**2)
    kappa = (1e-5, 1)
    resize_factor = 2  # Block size of the averaging before the heat simulation, can go down to 1 (~100 B VRAM per cell)
    folder_name = "metalens_large"  # tidy3d folder, all of its tasks are deleted after every iteration

    z_focus = 4000
    lens_size = 100
    lens_height = 3.5


    buffer_side = 1
    buffer_top = 1

    dl = 0.1
    min_steps_per_wl = 10


    rho_shape = (round(lens_size / dl), round(lens_size / dl), round(lens_height / dl))

    margin_side = 1.5
    thickness_substrate = 1
    space_top = 1.5
    z_source = -thickness_substrate / 2
    z_prop_monitor = lens_height + 1

    lx = ly = 2 * (lens_size + margin_side)
    lz = thickness_substrate + lens_height + space_top
    center_z = (lens_height + space_top - thickness_substrate) / 2