"""Capture the Grasshopper component screenshots. Run it in Rhino 8 (ScriptEditor), with the current plugin installed.

Each component is placed on an empty canvas and saved to docs/_images/components/<CA_name>.png; Plot 2D charts the
T30 of the Python shoebox example (docs/python/examples/simple_simulation_shoebox/), which reaches it over a hidden
wire. It captures what is missing or out of date, as docs/_images/fingerprints.json tells, and records the
fingerprints. Set ALL = True to capture everything. Your open Grasshopper document is restored at the end.

The example images are made by hand; see docs/developer_guide/docs.md.
"""

import os
import sys
import tempfile
from pathlib import Path

import clr  # noqa: F401
import Grasshopper
import Rhino
import System
from System.Drawing import Color
from System.Drawing import PointF
from System.Drawing import RectangleF
from System.Drawing.Imaging import ImageFormat

ALL = False

MARGIN = 20.0  # canvas units around what is captured
ZOOM = 2.0  # pixels per canvas unit
# The Worker component shows the worker's Python, which must exist. To show a neutral path instead of this computer's,
# the capture points the variable at a relative path and runs in a temporary folder that has an empty file there.
SHOWN_PYTHON = "~/.compas_acoustics/workers/0.1.0/bin/python"
PYTHON_VARIABLE = "COMPAS_ACOUSTICS_WORKER_PYTHON"
# What Plot 2D charts in its image: the T30 the Python shoebox example prints, per octave band and overall
PLOTTED_T30 = ([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0], [1.49, 1.27, 0.33, 0.20, 0.23, 0.20, 0.19], 0.27)

try:
    REPO = Path(__file__).resolve().parents[2]
except NameError:  # run through lamcp, which has no __file__
    REPO = Path(os.environ["COMPAS_ACOUSTICS_REPO"])
sys.path.insert(0, str(REPO / "docs" / "_ext"))

from ghcomponents import fingerprints  # noqa: E402
from ghcomponents import specs  # noqa: E402

IMAGES = REPO / "docs" / "_images"


def log(message):
    print(message)
    Rhino.RhinoApp.WriteLine("capture_grasshopper: " + message)


def _viewport(canvas, bounds, zoom):
    vp = Grasshopper.GUI.Canvas.GH_Viewport(canvas.Viewport)
    vp.Width = int((bounds.Width + 2 * MARGIN) * zoom)
    vp.Height = int((bounds.Height + 2 * MARGIN) * zoom)
    vp.Zoom = zoom
    vp.Tx = -(bounds.X - MARGIN) * zoom  # the translation is in pixels, after the zoom
    vp.Ty = -(bounds.Y - MARGIN) * zoom
    return vp


def _bounds(objects):
    rects = [RectangleF(o.Attributes.Bounds) for o in objects]
    result = rects[0]
    for r in rects[1:]:
        result = RectangleF.Union(result, r)
    return result


def render(canvas, objects, path, zoom=ZOOM):
    """Render the canvas area of ``objects`` to a PNG; the first render lays them out, the second is kept."""
    canvas.GenerateHiResImageTile(_viewport(canvas, _bounds(objects), zoom), Color.White).Dispose()
    bitmap = canvas.GenerateHiResImageTile(_viewport(canvas, _bounds(objects), zoom), Color.White)
    path.parent.mkdir(parents=True, exist_ok=True)
    bitmap.Save(str(path), ImageFormat.Png)
    bitmap.Dispose()


def _plugin_type(name):
    for assembly in System.AppDomain.CurrentDomain.GetAssemblies():
        if assembly.GetName().Name == "CompasAcoustics":
            return assembly.GetType(name)
    raise RuntimeError("the CompasAcoustics plugin is not loaded")


def _plotted_t30():
    """The shoebox example's T30 as Analyse Impulse Response outputs it: a ParameterGoo of the plugin."""
    bands, values, overall = PLOTTED_T30
    content = System.Activator.CreateInstance(
        _plugin_type("CompasAcoustics.Grasshopper.ParameterGoo+Content"),
        System.Array[System.Object](
            [
                "T30",
                "Reverberation Time (T30)",
                "Frequency (Hz)",
                "Time (s)",
                "bands",
                System.Array[System.Double](bands),
                System.Array[System.Array[System.Double]]([System.Array[System.Double](values)]),
                System.Double(overall),
                System.Array[System.String]([]),
            ]
        ),
    )
    return System.Activator.CreateInstance(_plugin_type("CompasAcoustics.Grasshopper.ParameterGoo"), System.Array[System.Object]([content]))


def _feed_plot(document, plot):
    """Wire the T30 into Plot 2D's data from a parameter left of the image; the wire is hidden."""
    source = Grasshopper.Kernel.Parameters.Param_GenericObject()
    source.CreateAttributes()
    source.Attributes.Pivot = PointF(-400, 100)
    source.PersistentData.Append(_plotted_t30())
    document.AddObject(source, False)
    port = next(p for p in plot.Params.Input if p.Name == "data")
    port.AddSource(source)
    port.WireDisplay = Grasshopper.Kernel.GH_ParamWireDisplay.hidden


def capture_component(canvas, component, guid):
    document = Grasshopper.Kernel.GH_Document()
    obj = Grasshopper.Instances.ComponentServer.EmitObject(System.Guid(guid))
    obj.CreateAttributes()
    obj.Attributes.Pivot = PointF(100, 100)
    document.AddObject(obj, False)
    plotted = component.key == "CA_Plot_2D"
    if plotted:
        _feed_plot(document, obj)
    canvas.Document = document  # this solves it: clear what the solution left, its warning colour among it
    document.Enabled = False
    for item in [obj] + list(obj.Params):
        if not plotted:
            item.ClearData()
            item.Phase = Grasshopper.Kernel.GH_SolutionPhase.Blank
        item.ClearRuntimeMessages()
    if not plotted:
        obj.Message = None
    render(canvas, [obj], IMAGES / "components" / (component.key + ".png"))
    document.Dispose()


def main(capture_all=None):
    capture_all = ALL if capture_all is None else capture_all
    canvas = Grasshopper.Instances.ActiveCanvas
    original = canvas.Document
    record = fingerprints.load()
    components = specs.load_components(specs.SPECS_DIR)
    guids = specs.read_component_guids(specs.CSHARP_DIR)
    stale = {s.name for s in fingerprints.stale_components(components, record, IMAGES)}
    python = System.Environment.GetEnvironmentVariable(PYTHON_VARIABLE)
    cwd = System.Environment.CurrentDirectory
    stand_in = Path(tempfile.mkdtemp()) / SHOWN_PYTHON
    stand_in.parent.mkdir(parents=True)
    stand_in.touch()
    System.Environment.CurrentDirectory = str(stand_in.parents[len(Path(SHOWN_PYTHON).parts) - 1])
    System.Environment.SetEnvironmentVariable(PYTHON_VARIABLE, SHOWN_PYTHON)
    try:
        for component in components:
            if capture_all or component.key in stale:
                capture_component(canvas, component, guids[component.key])
                fingerprints.record_component(record, component)
                fingerprints.save(record)
                log("captured {}".format(component.key))
    finally:
        System.Environment.SetEnvironmentVariable(PYTHON_VARIABLE, python)
        System.Environment.CurrentDirectory = cwd
        canvas.Document = original


if __name__ == "__main__":
    main()
