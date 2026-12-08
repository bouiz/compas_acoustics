using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CompasAcoustics.Pb;
using GH_IO.Serialization;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Parameters;
using Grasshopper.Kernel.Types;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>
    /// Simulate Binaural and Simulate Ambisonics: the hybrid method in the worker, started by Run. A subclass names its method
    /// and its output, and gives the settings only it has.
    /// </summary>
    public abstract class SimulateHybridComponent : SimulateComponent
    {
        protected SimulateHybridComponent(string key) : base(key) { }

        /// <summary>
        /// A late_envelope input that holds a boolean reads as a mode: true as directional, false as off. The former normalize
        /// input, saved before hrtf (before run, without one), is read and dropped, so the inputs after it keep their values.
        /// A definition saved before the target_rt input reads without it, and the input comes back after reference.
        /// </summary>
        public override bool Read(GH_IReader reader)
        {
            // Grasshopper reads the saved inputs by position: an input the definition did not save must not take a place
            var target = SavedInput(reader, "target_rt") ? null : Params.Input.Find(p => p.Name == "target_rt");
            if (target != null)
                Params.UnregisterInputParameter(target, false);
            // before base.Read: a boolean does not survive Grasshopper's read into a text input
            var toggle = SavedBoolean(reader, "late_envelope");
            // Grasshopper reads the saved inputs by position: the removed input saved as a port needs its place while they are read
            Param_Boolean? former = null;
            if (SavedInput(reader, "normalize"))
            {
                former = new Param_Boolean { Name = "normalize", NickName = "normalize", Optional = true };
                Params.RegisterInputParam(former, Params.Input.FindIndex(p => p.Name == (TakesHrtf ? "hrtf" : "run")));
            }
            var read = base.Read(reader);
            if (former != null)
            {
                Params.UnregisterInputParameter(former, true);
                Params.OnParametersChanged();
            }
            if (target != null)
            {
                Params.RegisterInputParam(target, Params.Input.FindIndex(p => p.Name == "reference") + 1);
                Params.OnParametersChanged();
            }
            if (ControlPort("late_envelope") is Param_String port)
            {
                var value = ControlState.PersistentAll(port).FirstOrDefault();
                var mode = string.IsNullOrEmpty(value) ? toggle switch { true => "directional", false => "off", _ => null }
                    : string.Equals(value, "true", StringComparison.OrdinalIgnoreCase) ? "directional"
                    : string.Equals(value, "false", StringComparison.OrdinalIgnoreCase) ? "off"
                    : null;
                if (mode != null)
                {
                    port.PersistentData.Clear();
                    port.PersistentData.Append(new GH_String(mode));
                }
            }
            return read;
        }

        protected override IGH_Param? CreateParam(PortSpec port, bool input) => (input, port.Name) switch
        {
            (true, "scene") => new Param_Scene(),
            (true, "reference") => new Param_ImpulseResponse(),
            (false, _) => new Param_ImpulseResponse(),
            _ => null,
        };

        private IReadOnlyList<Control>? _controls;
        private string _tail = "ray_tracing";

        public override bool ControlEnabled(string port) => port != "late_envelope" || !HybridRun.LateEnvelopeRests(_tail);

        public override float MinBodyWidth => SharedBodyWidth;

        /// <summary>ISM order, the method's own controls, Tail, Diffraction, Late envelope, the method's own buttons, Run.</summary>
        public override IReadOnlyList<Control> Controls => _controls ??= new Control[] { SimulateMonoComponent.IsmOrder }
            .Concat(MethodControls)
            .Append(new DropdownControl("tail", HybridRun.Tails))
            .Append(new DropdownControl("diffraction", HybridRun.Diffraction))
            .Append(new DropdownControl("late_envelope", HybridRun.LateEnvelopes))
            .Concat(MethodButtons)
            .Append(new ButtonControl("run", "Run"))
            .ToList();

        /// <summary>The controls of the method's own inputs, after the ISM order.</summary>
        protected virtual IEnumerable<Control> MethodControls => Array.Empty<Control>();

        /// <summary>The buttons of the method's own inputs, before Run.</summary>
        protected virtual IEnumerable<Control> MethodButtons => Array.Empty<Control>();

        /// <summary>The ambisonic order the method renders; null for a method without one.</summary>
        protected virtual int? ShOrder => null;

        /// <summary>Whether the method renders with an HRTF set.</summary>
        protected virtual bool TakesHrtf => false;

        /// <summary>The HRTF set chosen for the method, whether its input is shown or hidden; null for the default or a method without one.</summary>
        internal string? Hrtf(IGH_DataAccess access) => TakesHrtf ? Text(access, "hrtf") : null;

        protected override void Solve(IGH_DataAccess access)
        {
            if (Required<SceneGoo>(access, "scene") is not { } scene)
                return;
            var references = Items<ImpulseResponseGoo>(access, "reference").Where(ir => ir != null).ToList();
            var reference = references.Count == 0 ? null : references;
            var tail = HybridRun.Tail(Text(access, "tail"), reference != null);
            _tail = tail;
            // checked before 'run' so that it shows as soon as the tail is chosen, not only after pressing Run
            if (HybridRun.TailProblem(tail, reference != null) is { } problem)
            {
                if (reference != null)
                {
                    Error(problem);
                    Status("set Tail to Reference");
                }
                else
                {
                    Warn(problem);
                    Status("connect a reference");
                }
                SetResponses(access, scene);
                return;
            }
            // the guid check below passes a reference kept from an earlier model when Source and Receiver did not solve again
            if (reference != null && HybridRun.Stale(reference, scene))
            {
                Hold(access, scene);
                if (Value<bool>(access, "run") == true || Pressed("run"))
                {
                    Error(HybridRun.StaleReference);
                    Status("rerun Simulate Mono first");
                }
                else
                    Warn(HybridRun.StaleReference);
                return;
            }
            var targetRt = Items<double>(access, "target_rt");
            if (tail == "target" && targetRt.Count == 0)
            {
                Warn("tail 'target' needs target_rt: one reverberation time in s for every octave band, or eight, 63 Hz to 8 kHz.");
                Status("connect target_rt");
                SetResponses(access, scene);
                return;
            }
            if (tail != "target" && targetRt.Count > 0)
            {
                Warn("target_rt is the decay of tail 'target': choose the tail target, or disconnect target_rt.");
                Status("choose tail target");
                SetResponses(access, scene);
                return;
            }
            var shOrder = ShOrder;
            var hrtf = Hrtf(access);
            var ismOrder = Value<int>(access, "ism_order");
            var diffraction = Text(access, "diffraction");
            var seed = Value<int>(access, "seed");
            Dictionary<string, object?> settings;
            Dictionary<string, ImpulseResponseData>? refs;
            try
            {
                settings = HybridRun.Settings(tail, ismOrder, diffraction, Text(access, "late_envelope"), seed, reference, scene.SamplingRate, scene.Sources, scene.Receivers,
                    targetRt, out refs);
            }
            catch (ArgumentException e)
            {
                Error(e.Message);
                return;
            }
            if (shOrder is int sh)
                settings["sh_order"] = (long)sh;
            if (hrtf != null)
                settings["hrtf"] = hrtf;
            if (Value<int>(access, "n_rays") is int rays)
            {
                if (HybridRun.TracesRays(tail, Text(access, "late_envelope")))
                    settings["n_rays"] = (long)rays;
                else
                    Remark("n_rays is not used: the method traces no rays itself (an Eyring, Sabine or target tail, or a given reference without a directional late envelope). Set the reference's rays on Simulate Mono.");
            }
            Simulate(access, scene, Request(scene, settings, refs));
        }

        protected override async Task<object?> Call(Background request, string callId, CancellationToken cancel)
        {
            await Task.Run(Worker.EnsureStarted, cancel).ConfigureAwait(false);
            if (!Worker.Hybrid)
                throw new WorkerException($"{Name} needs a worker with pyFDN: press Install on the Worker component.");
            return await base.Call(request, callId, cancel).ConfigureAwait(false);
        }
    }

    public sealed class SimulateBinauralComponent : SimulateHybridComponent
    {
        public SimulateBinauralComponent() : base("CA_Simulate_Binaural") { }
        protected override string SpecKey => "CA_Simulate_Binaural";
        public override Guid ComponentGuid => new Guid("2c46c2f3-7b8b-43fd-ba7b-b249681d829b");
        protected override string Method => "binaural";
        protected override string Output => "irs";
        protected override bool TakesHrtf => true;

        // empty is the KU 100; the button chooses the user's own SOFA set, and a File Path wired to hrtf wins
        protected override IEnumerable<Control> MethodButtons => new Control[] { new ButtonControl("hrtf", "HRTF...") };

        public override bool HandlesButton(string port) => port == "hrtf";

        public override void OnButton(string port)
        {
            if (port == "hrtf")
                FileButtons.Choose(this, port, "HRTF set of the binaural responses", "SOFA HRTF set", ".sofa");
        }

        public override string? ButtonLabel(string port) => port == "hrtf" ? FileButtons.Label(this, port, "HRTF: ", "HRTF: KU100") : null;

        protected override void AppendMenu(System.Windows.Forms.ToolStripDropDown menu) => FileButtons.AppendClear(this, menu, "hrtf", "Use KU100");
    }

    public sealed class SimulateAmbisonicsComponent : SimulateHybridComponent
    {
        public SimulateAmbisonicsComponent() : base("CA_Simulate_Ambisonics") { }
        protected override string SpecKey => "CA_Simulate_Ambisonics";
        public override Guid ComponentGuid => new Guid("5da5e5fc-80d6-4a8a-9170-91d3d3a3f94d");
        protected override string Method => "ambisonics";
        protected override string Output => "irs";

        private static readonly string[] AmbisonicOrders = { "1", "2", "3", "4", "5", "6", "7" };

        // the component's own choice, not an input: 1 (the method's default) to 7
        protected override IEnumerable<Control> MethodControls => new Control[]
        {
            new StepSliderControl("sh_order", AmbisonicOrders, "1", AmbisonicOrders, "Ambisonic order"),
        };

        protected override int? ShOrder => int.Parse(Choice("sh_order"), System.Globalization.CultureInfo.InvariantCulture);
    }
}
