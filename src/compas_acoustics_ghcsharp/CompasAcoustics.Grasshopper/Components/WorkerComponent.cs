using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Threading.Tasks;
using Grasshopper.GUI.Canvas;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Parameters;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>The worker's state, Python, version and schema, with Install (in the background, with its log), Restart and Open log.</summary>
    public sealed class WorkerComponent : ComponentBase
    {
        private readonly object _lock = new();
        private readonly List<string> _log = new();
        private bool _installing;
        private string? _installError;

        public WorkerComponent() : base("CA_Worker") { }
        protected override string SpecKey => "CA_Worker";
        public override Guid ComponentGuid => new Guid("5f0b1c2e-7a43-5d8e-9c61-2b7e4a9d3f10");

        protected override IGH_Param? CreateParam(PortSpec port, bool input) => port.Name switch
        {
            "running" => new Param_Boolean(),
            _ => new Param_String(),
        };

        public override IReadOnlyList<Control> Controls { get; } = new Control[]
        {
            new ButtonControl("install", "Install"),
            new ButtonControl("restart", "Restart"),
            new ButtonControl("open_log", "Open log"),
        };

        /// <summary>Asks whether to replace the installed worker at the given interpreter; the tests replace it.</summary>
        internal Func<string, bool> ConfirmReplace { get; set; } = python =>
            Rhino.UI.Dialogs.ShowMessage(ReplaceQuestion(python), CategoryName, Rhino.UI.ShowMessageButton.YesNo, Rhino.UI.ShowMessageIcon.Warning)
                == Rhino.UI.ShowMessageResult.Yes;

        /// <summary>Installs the worker, logging what it does; the tests replace it.</summary>
        internal Action<Worker, Action<string>> Installer { get; set; } = (worker, log) =>
            new WorkerInstaller(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), Versions.Requirement, worker.StopAll).Install(log);

        private static string ReplaceQuestion(string python) =>
            $"A worker is installed at {python}. Install replaces it, which stops the running workers and can download several GB. Replace it?";

        /// <summary>Whether an installation runs; Install and Restart wait for it.</summary>
        public bool Installing
        {
            get
            {
                lock (_lock)
                    return _installing;
            }
        }

        public override bool ControlEnabled(string port) => port == "open_log" || !Installing;

        // at once, not in a solution: the confirmation is a modal dialog
        public override bool HandlesButton(string port) => port == "install";

        public override void OnButton(string port)
        {
            if (port != "install" || Installing)
                return;
            var worker = Worker;
            if (worker.Python is string python && !ConfirmReplace(python))
                return;
            Install(worker);
            ExpireSolution(true);
        }

        public override void CreateAttributes() => m_attributes = new WorkerUi(this);

        /// <summary>
        /// A definition saved before the log output: the outputs it did not save are set aside while Grasshopper reads the saved
        /// ones by position, so that none is reported missing, and come back after it.
        /// </summary>
        public override bool Read(GH_IO.Serialization.GH_IReader reader)
        {
            var saved = 0;
            while (reader.ChunkExists("param_output", saved))
                saved++;
            var absent = Params.Output.Skip(saved).ToList();
            foreach (var port in absent)
                Params.UnregisterOutputParameter(port, false);
            var read = base.Read(reader);
            foreach (var port in absent)
                Params.RegisterOutputParam(port);
            return read;
        }

        public override void AddedToDocument(GH_Document document)
        {
            base.AddedToDocument(document);
            Worker.StateChanged += OnStateChanged;
        }

        public override void RemovedFromDocument(GH_Document document)
        {
            Worker.StateChanged -= OnStateChanged;
            base.RemovedFromDocument(document);
        }

        private void OnStateChanged() =>
            Rhino.RhinoApp.InvokeOnUiThread(new Action(() => OnPingDocument()?.ScheduleSolution(1, _ => ExpireSolution(false))));

        private static string StateLine(Worker worker) =>
            MessageText.WorkerLine(worker.State, worker.StartedAt is DateTime t ? (DateTime.Now - t).TotalSeconds : null);

        /// <summary>The lines the body shows: state, Python, version and schema.</summary>
        public static string[] Lines(Worker worker)
        {
            var version = worker.State == WorkerState.Running
                ? $"compas_acoustics {worker.RunningVersion}, schema ok"
                : worker.Incompatible
                    ? "schema mismatch: press Install"
                    : $"plugin {Versions.Plugin}";
            return new[] { StateLine(worker), worker.Python ?? "no Python: press Install", version };
        }

        protected override void Solve(IGH_DataAccess access)
        {
            var worker = Worker;
            string log;
            string? installError;
            bool installing;
            lock (_lock)
                (log, installing, installError) = (string.Join("\n", _log), _installing, _installError);
            if (Pressed("restart") && !installing && worker.State != WorkerState.Starting)
                Task.Run(() =>
                {
                    try
                    {
                        worker.Restart();
                    }
                    catch (Exception)
                    {
                        // LastError says why; the state change solves this component again
                    }
                });
            if (Pressed("open_log"))
                OpenWorkerLog();
            Status(installing ? "installing" : StateLine(worker), log.Length > 0 ? log.Split('\n').Last() : null);
            if (installError != null)
                Error(installError);
            else if (worker.LastError is string error && worker.State != WorkerState.Running && !installing)
                Warn(WorkerException.Summary(error));
            access.SetData("python", worker.Python);
            access.SetData("version", worker.State == WorkerState.Running ? worker.RunningVersion : null);
            access.SetData("running", worker.State == WorkerState.Running);
            access.SetData("log", log);
        }

        private void Install(Worker worker)
        {
            lock (_lock)
            {
                _installing = true;
                _installError = null;
                _log.Clear();
            }
            Task.Run(() =>
            {
                string? error = null;
                try
                {
                    Installer(worker, Log);
                }
                catch (Exception e)
                {
                    // not only WorkerException: a locked file or a missing program must end the run too
                    error = e.Message;
                    Log(e.Message);
                }
                if (error == null)
                {
                    Log("Starting the worker...");
                    try
                    {
                        worker.Restart();
                    }
                    catch (Exception)
                    {
                        // LastError says why
                    }
                }
                lock (_lock)
                    (_installing, _installError) = (false, error);
                Refresh();
            });
        }

        private void Log(string line)
        {
            lock (_lock)
                _log.Add(line);
            Refresh();
        }

        private void Refresh()
        {
            try
            {
                Rhino.RhinoApp.InvokeOnUiThread(new Action(() => OnPingDocument()?.ScheduleSolution(100, _ => ExpireSolution(false))));
            }
            catch (Exception)
            {
                // outside Rhino (tests) there is no UI thread to solve on
            }
        }
    }

    /// <summary>The Worker component's body: its buttons, then three lines of state.</summary>
    public sealed class WorkerUi : ComponentUi
    {
        private const float LineHeight = 10;

        public WorkerUi(WorkerComponent owner) : base(owner) { }

        protected override float ExtraHeight => 3 * LineHeight + 4;

        protected override void Layout()
        {
            base.Layout();
            var b = Bounds;
            Bounds = new RectangleF(b.X, b.Y, Math.Max(b.Width, 150), b.Height);
        }

        protected override void RenderExtra(GH_Canvas canvas, Graphics g)
        {
            var area = ExtraArea;
            var font = ChartPainter.Small;
            using var format = new StringFormat { Trimming = StringTrimming.EllipsisPath, FormatFlags = StringFormatFlags.NoWrap };
            var lines = WorkerComponent.Lines(Worker.Instance);
            for (var i = 0; i < lines.Length; i++)
                g.DrawString(lines[i], font, Brushes.Black, new RectangleF(area.Left + 3, area.Top + 2 + i * LineHeight, Bounds.Width - 6, LineHeight), format);
        }
    }
}
