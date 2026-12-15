Export Simulation writes what a simulation produced as files that other software reads: the scene's objects,
materials, sources and receivers with the settings in `simulation.json`, and each impulse response as a 32-bit float
WAV file with its JSON metadata. The format is described in [Simulation export format](../../api/compas_acoustics.exchange.md).

### Exporting

* Connect the scene, and the impulse responses of a Simulate component to `irs`. Without responses, the scene is
  exported alone.
* Press **Export...** and choose a file: `office.zip` writes the folder `office` and, with Write on **folder and
  zip**, the archive `office.zip` beside it. With Write on **folder**, only the folder.
* Exporting again to the same name replaces that export. A folder that holds other files is refused.
* `path` gives the last file or folder written.

### Rhino objects

An acoustic object made from geometry referenced from the Rhino document carries the Rhino object's id as its
`external_id`, so that software reading the export, for example the Rhino file imported in another tool, can find the
object again. Geometry drawn in Grasshopper, or internalised, has none.

### Units

Positions are in metres, as compas_acoustics simulates them. Model in metres, or scale the geometry before the Acoustic
Object component.
