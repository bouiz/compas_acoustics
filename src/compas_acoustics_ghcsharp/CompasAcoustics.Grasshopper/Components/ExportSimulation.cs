using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using CompasAcoustics.Pb;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Data;
using Grasshopper.Kernel.Parameters;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>
    /// Export Simulation: the scene and its impulse responses as files other software reads, through the worker's
    /// <c>export_simulation</c> (compas_acoustics.exchange): a folder with <c>simulation.json</c> and one WAV per pair, and by
    /// default a zip archive of it. Acoustic objects made from Rhino geometry carry their Rhino object id.
    /// </summary>
    public sealed class ExportSimulationComponent : ComponentBase
    {
        private const string FolderAndZip = "folder and zip";
        private const string FolderOnly = "folder";
        private static readonly string[] Writes = { FolderAndZip, FolderOnly };

        public ExportSimulationComponent() : base("CA_Export_Simulation") { }
        protected override string SpecKey => "CA_Export_Simulation";
        public override Guid ComponentGuid => new Guid("5c0b8e2a-7f3d-4a61-b9e4-2d6f1a8c3e57");

        protected override IGH_Param? CreateParam(PortSpec port, bool input) => (input, port.Name) switch
        {
            (true, "scene") => new Param_Scene(),
            (true, "irs") => new Param_ImpulseResponse(),
            (false, _) => new Param_String(),
            _ => null,
        };

        public override IReadOnlyList<Control> Controls { get; } = new Control[]
        {
            new DropdownControl("write", Writes, FolderAndZip, Title: "Write"),
            new ButtonControl("export", "Export..."),
        };

        /// <summary>What Export writes: the inputs of the last solution.</summary>
        private sealed record LastRequest(SceneData Scene, List<object?> Irs, string? Name);

        private LastRequest? _last;
        private string? _written;
        private string? _note;

        public override bool HandlesButton(string port) => port == "export";

        public override void OnButton(string port)
        {
            if (!HandlesButton(port))
                return;
            var last = _last;
            if (last == null)
            {
                Rhino.UI.Dialogs.ShowMessage("Connect a scene to Export Simulation first.", CategoryName);
                return;
            }
            var name = last.Name ?? (string.IsNullOrEmpty(last.Scene.Name) ? "simulation" : last.Scene.Name);
            var dialog = new Eto.Forms.SaveFileDialog { Title = "Export simulation", FileName = name + ".zip" };
            dialog.Filters.Add(new Eto.Forms.FileFilter("Simulation (folder and zip)", ".zip"));
            if (dialog.ShowDialog(Rhino.UI.RhinoEtoApp.MainWindow) != Eto.Forms.DialogResult.Ok || string.IsNullOrEmpty(dialog.FileName))
                return;
            var folder = Target(dialog.FileName);
            var kwargs = new Dictionary<string, object?>
            {
                ["name"] = name,
                ["external_ids"] = RhinoReferences.Of(last.Scene.AcousticObjects.Select(o => o.Guid)),
                ["archive"] = Choice("write") != FolderOnly,
            };
            Status("exporting...");
            global::Grasshopper.Instances.RedrawCanvas();
            Task.Run(() =>
            {
                string? written = null;
                string note;
                try
                {
                    var result = (IDictionary<string, object?>)Worker.Call("export_simulation", new object?[] { last.Scene, last.Irs, folder }, kwargs)!;
                    written = (string?)result["path"];
                    var count = last.Irs.Count;
                    note = count == 0
                        ? $"Exported the scene without impulse responses to {written}."
                        : $"Exported {count} impulse response(s) to {written}.";
                    if (result.TryGetValue("warnings", out var warnings) && warnings is IEnumerable<object?> texts)
                        note = string.Join(" ", new[] { note }.Concat(texts.OfType<string>()));
                }
                catch (Exception e) when (e is WorkerException or System.Net.Http.HttpRequestException)
                {
                    note = "Export failed: " + (e is WorkerException ? ErrorText(e) : e.Message);
                }
                (_written, _note) = (written ?? _written, note);
                Rhino.RhinoApp.InvokeOnUiThread(new Action(() => ExpireSolution(true)));
            });
        }

        /// <summary>The folder the dialog's file stands for: <c>office.zip</c> is the folder <c>office</c> and its archive.</summary>
        public static string Target(string chosen) =>
            Path.GetExtension(chosen).Equals(".zip", StringComparison.OrdinalIgnoreCase) ? Path.ChangeExtension(chosen, null) : chosen;

        protected override void BeforeSolveInstance()
        {
            _last = null;
            base.BeforeSolveInstance();
        }

        protected override void Solve(IGH_DataAccess access)
        {
            if (Required<SceneGoo>(access, "scene") is not { Value: { } scene })
                return;
            access.GetDataTree("irs", out GH_Structure<ImpulseResponseGoo> tree);
            var irs = (tree?.FlattenData() ?? new List<ImpulseResponseGoo>()).Where(ir => ir?.Value != null).Select(ir => (object?)ir.Value).ToList();
            _last = new LastRequest(scene, irs, Text(access, "name"));
            if (_note != null)
            {
                Remark(_note);
                _note = null;
            }
            Status(irs.Count == 0 ? "scene only" : $"{irs.Count} impulse response(s)");
            access.SetData("path", _written);
        }
    }
}
