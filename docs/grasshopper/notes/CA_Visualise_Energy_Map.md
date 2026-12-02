### Reading the colour bar

The component draws a 4 m long colour bar in the plane of the map and centres it along the map's right
edge, as you see it in the Top view or, for a wall, from the side its normal points to.

* The title is `dB(A)` or, for one band, for example `SPL 500 Hz [dB]`. The component labels both ends to 0.1 dB, more
  finely if the scale spans less than about 0.5 dB, and adds round steps in between.
* An end that levels go past reads `<=` or `>=`: with a fixed `range`, or `<=` with points that no energy reaches.
* If all levels are equal, there is a single box with one number.
* A grey box labelled "outside" appears if parts of the map are outside the room or inside an obstacle.
* If the ends of `range` are equal or not finite, the component warns and uses the lowest and highest level instead.

Changing the band or the range updates the bar without a new run. The Preview button shows or hides the map and the
bar together.

### How the component computes the map

* It meshes the surface into faces no larger than `spacing`, with one point at the centre of each face.
* Each point gets the direct sound, the first-order image sources and pyroomacoustics' rays past them, from each
  source's level at 1 m (`spl` on the Source). With several sources, it adds their energies.
* It traces the rays on a 1 m grid whatever the spacing, so a finer map costs little more.
* It scales the rays per source with the room's volume and the length of the response, for about 16000 hits per point
  (20000 to 250000 rays), with a fixed seed: the same scene gives the same map.
* Faces outside the room or inside an obstacle turn grey, and `values` gives them NaN.

### Running

The map takes seconds, and it shares the worker with the components that run on every change of the scene, so it
starts only when you press Run. Until then the last map stays on screen. Changing the band or the range redraws it
without a new run.
