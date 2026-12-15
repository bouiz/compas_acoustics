# Simulation export format

`compas_acoustics.exchange` writes a simulated scene as plain files that other software reads without
compas_acoustics: a JSON file and standard WAV files. In Grasshopper, the
[Export Simulation](../grasshopper/components/CA_Export_Simulation.md) component writes the same files.

## Layout

A folder, and by default a zip archive with the same entries at its root:

```text
office/
  simulation.json
  irs/000_talker__desk.wav    32-bit float WAV, peak-normalized
  irs/000_talker__desk.json   the response's metadata (ImpulseResponse.metadata)
  irs/001_talker__door.wav
  irs/001_talker__door.json
office.zip
```

## simulation.json

`simulation.schema.json`, installed next to the module (`compas_acoustics.exchange.SCHEMA_PATH`), is the reference
(JSON Schema 2020-12). Readers ignore fields they do not know; `version` changes only when old readers could no longer
read a file.

| Field | Content |
|---|---|
| `format`, `version` | `"compas_acoustics.simulation"`, `1` |
| `generator` | `{"name": "compas_acoustics", "version": "…"}` |
| `name`, `created` | the simulation's name; when it was exported (ISO 8601, UTC) |
| `length_unit`, `up_axis` | `"m"`, `"z"`: every position is in metres, Z up |
| `method`, `settings` | `mono`, `ambisonics` or `binaural`, and how the responses were generated (`ImpulseResponse.generation`); `null` and `{}` when the scene was not simulated |
| `sampling_rate` | of the simulation, in Hz |
| `frequency_bands` | the centre frequencies, in Hz, of the materials' coefficients |
| `materials[]` | `name` (unique), `category`, `description`, `absorption`, `scattering` and `transmission`: one coefficient per band, an empty list when not given |
| `objects[]` | `id` (the acoustic object's guid), `name`, `group`, `role`, `material` (a material's name) and `external_id`: the object's id in the tool its geometry came from, such as the Rhino object id, or `null` |
| `sources[]` | `id`, `name`, `position`, `direction` |
| `receivers[]` | `id`, `name`, `position`, `direction`, `up` |
| `responses[]` | `source_id`, `receiver_id`, `file` (relative, in `irs/`), `channels`, `sample_rate`, `samples`, `format` (`mono`, `binaural` or `ambisonic`), `ambisonic_order`, `channel_order` (`acn`), `normalization` (`sn3d` or `n3d`), `gain_to_raw` |

The WAV files are peak-normalized. Their samples times `gain_to_raw` give each response at the level it was
simulated, so the level differences between pairs are kept.

## Reading it without compas_acoustics

```python
import json
from pathlib import Path

import soundfile as sf

folder = Path("office")
simulation = json.loads((folder / "simulation.json").read_text(encoding="utf-8"))
receivers = {r["id"]: r for r in simulation["receivers"]}
for response in simulation["responses"]:
    samples, rate = sf.read(folder / response["file"])
    samples = samples * response["gain_to_raw"]  # the simulated level
    print(receivers[response["receiver_id"]]["name"], response["format"], samples.shape, rate)
```

With compas_acoustics, `read_simulation` reads a folder or a zip archive and gives each response as an
`ImpulseResponse`.

# ::: compas_acoustics.exchange
