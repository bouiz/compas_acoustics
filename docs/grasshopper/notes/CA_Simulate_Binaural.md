### The tail

* **Tail** chooses the decay the late field follows: `ray_tracing` traces its own reference, `reference` follows the
  responses connected to `reference`, `eyring` and `sabine` predict the decay without a simulation, and `target` takes
  the reverberation time provided in `target_rt`.
* With Tail on Target, connect `target_rt`: one reverberation time in seconds for all octave bands, or eight values
  from 63 Hz to 8 kHz. Every surface then takes the absorption that gives this time by Eyring's formula, so the
  model's materials set only the scattering. If no absorption can give the time in a band, the run fails and names
  the band and its feasible range. Tail on Target without `target_rt`, or `target_rt` with another tail, gives a
  warning and no run.
* A connected reference needs Tail on Reference, and Tail on Reference needs a reference. Any other combination is an
  error.
* The reference has to come from Simulate Mono, simulated for the same scene, with one response per source and
  receiver. Simulate Binaural refuses a reference that Simulate Mono kept from an earlier model: rerun Simulate Mono first. The
  wire also makes Grasshopper run the ray tracing first.
* **Late envelope** on `omni` scales the late field per band to the late energy of the reference. On `directional` it
  does the same, and also scales each delay line to the share of the ray-traced energy from its direction. With an
  Eyring, Sabine or target tail there is no reference to follow: the dropdown rests and the late envelope is off.

### Rays and seed

* With `n_rays` empty, Simulate Binaural takes Vorländer's count from the room's volume, at least 20000, as Simulate Mono does.
  It traces rays for the reference of a `ray_tracing` tail, or for the directional histograms of a given reference.
  When it traces no rays (an Eyring, Sabine or target tail, or a given reference without a directional late envelope),
  it ignores `n_rays` and says so in a remark.
* The seed starts at 42, as in the method. It drives the feedback matrices, the delay jitter and the traced rays.
  With the same seed, Simulate Binaural and Simulate Ambisonics up to ambisonic order 3 give the same late field.

### Diffraction

Edge diffraction works around obstacles and at the edges of the room's boundary that open wider than 180°. `btms` is
the slowest method.

### HRTF

Without a set of your own, Simulate Binaural uses the Neumann KU 100. Choose a .sofa file with the HRTF... button, or
connect a File Path, which takes precedence. The component's message names the set in use.

### Running

A simulation takes seconds to minutes, and Grasshopper recomputes a component on every change of its inputs, so Simulate Binaural
starts only when you press Run. Until then it passes on the responses of the last run. When the scene differs from the
one of the last run, the message reads "model changed, rerun the simulation".

### Order of the responses

`irs` holds one response per source and receiver: receiver by receiver, with the sources in scene order within each.
