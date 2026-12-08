### Presets

`survey` measures from 13 directions and gives a quick first look. Its random-incidence coefficient can be up to 0.29
off near the onset of grating lobes, so use `standard` (97 directions) for the values a room model takes. Polar
Preview shows the polar response of every direction measured.

### Running

* The geometric method runs when its inputs change, in seconds. Kirchhoff and BEM take minutes to hours and run only
  when you press Run.
* Scattering Lab adds a Run button when nothing connects to `run`. Press it again to run again with the same inputs.
* `max_bounces` starts at 20.

### Outputs

* `scattering` covers the 7 material octave bands. Scattering Lab fills an octave it did not simulate from the nearest
  one. Connect it to the scattering of Construct Material, not to diffusion.
* `diffusion` is the normalised diffusion coefficient d_n = (d - d_ref) / (1 - d_ref) (ISO 17497-2). It can be
  negative, and stays empty when the result has none. It pairs with `octaves` (6 bands in the ISO range), not with
  `scattering`.
