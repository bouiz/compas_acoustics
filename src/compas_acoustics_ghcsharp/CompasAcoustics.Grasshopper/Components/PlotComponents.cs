using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using GH_IO.Serialization;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Data;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>Which of the data Plot 2D charts: every parameter, or the one named by <c>select</c>; the time and frequency curves always.</summary>
    public static class PlotSelection
    {
        public static readonly string[] Names = { "EDT", "T20", "T30", "C50", "C80", "D50", "DRR", "Ts", "STI", "G", "SPL", "LF" };

        public static readonly string[] Titles =
        {
            "Early Decay Time", "Reverberation Time", "Reverberation Time", "Clarity", "Clarity", "Definition", "Direct-to-Reverberant Ratio",
            "Center Time", "Speech Transmission Index", "Sound Strength", "Sound Pressure Level", "Lateral Energy Fraction",
        };

        /// <summary>The sentence under the dropdown for each choice ("all" for All); edit the wording here.</summary>
        public static readonly IReadOnlyDictionary<string, string> Descriptions = new Dictionary<string, string>
        {
            ["all"] = "Every parameter the connected responses have.",
            ["EDT"] = "Early decay time: the time for a 60 dB decay, from the 0 to -10 dB slope of the Schroeder decay curve (ISO 3382-1).",
            ["T20"] = "Reverberation time: the time for a 60 dB decay, extrapolated from the -5 to -25 dB range of the decay curve (ISO 3382-1).",
            ["T30"] = "Reverberation time: the time for a 60 dB decay, extrapolated from the -5 to -35 dB range of the decay curve (ISO 3382-1).",
            ["C50"] = "Clarity for speech: the energy of the first 50 ms over the later energy, in dB (ISO 3382-1).",
            ["C80"] = "Clarity for music: the energy of the first 80 ms over the later energy, in dB (ISO 3382-1).",
            ["D50"] = "Definition: the share of the energy arriving in the first 50 ms, in percent (ISO 3382-1).",
            ["Ts"] = "Centre time: the centre of gravity of the squared impulse response, in seconds after the direct sound (ISO 3382-1).",
            ["DRR"] = "Direct-to-reverberant ratio: the energy of the direct sound over that of the reflected sound, in dB; a main cue for the perceived distance of a source.",
            ["STI"] = "Speech transmission index: how intelligible speech is at the receiver, from 0 (unintelligible) to 1 (perfect) (IEC 60268-16).",
            ["G"] = "Strength: the level relative to the same source's free-field level at 10 m, in dB (ISO 3382-1).",
            ["SPL"] = "Sound pressure level: from the source's level and G; the single number is the A-weighted total.",
            ["LF"] = "Early lateral energy fraction: the share of the early sound that arrives from the sides; higher values give a wider apparent source (ISO 3382-1). Needs an ambisonic response.",
        };

        public static string Description(string choice) => Descriptions.TryGetValue(choice, out var text) ? text : "";

        public static readonly string[] Options = new[] { "all" }.Concat(Names).ToArray();

        public static readonly string[] Labels = new[] { "All" }.Concat(Names).ToArray();

        public static readonly string[] MenuLabels = new[] { "All" }.Concat(Names.Select((n, i) => $"{n} ({Titles[i]})")).ToArray();

        public static bool IsCurve(ParameterGoo.Content p) => p.XScale != "bands";

        public static IReadOnlyList<ParameterGoo.Content> Select(IReadOnlyList<ParameterGoo.Content> data, string? select, Action<string> warn)
        {
            if (string.IsNullOrEmpty(select) || select == "all")
                return data;
            var chosen = data.Where(p => IsCurve(p) || p.Name == select).ToList();
            if (data.Any(p => !IsCurve(p)) && chosen.All(IsCurve))
                warn(select == "LF"
                    ? "LF is not in the connected data: it needs an ambisonic response (Simulate Ambisonics)."
                    : $"{select} is not in the connected data.");
            return chosen;
        }

        /// <summary>
        /// One chart per parameter: the inputs that share a parameter and an x grid overlaid, a series per input (per channel of
        /// an input of several), labelled by what tells them apart, their scene, their pair or both, numbered where nothing does;
        /// the title names what they share, so an input alone is titled with its scene and pair.
        /// </summary>
        public static List<ParameterGoo.Content> Overlay(IReadOnlyList<ParameterGoo.Content> data)
        {
            var groups = new List<List<ParameterGoo.Content>>();
            foreach (var p in data)
            {
                if (groups.FirstOrDefault(g => SharesAChart(g[0], p)) is { } group)
                    group.Add(p);
                else
                    groups.Add(new List<ParameterGoo.Content> { p });
            }
            return groups.Select(Merged).ToList();
        }

        private static bool SharesAChart(ParameterGoo.Content a, ParameterGoo.Content b) =>
            a.Name == b.Name && a.XUnit == b.XUnit && a.YUnit == b.YUnit && a.XScale == b.XScale && a.Frequencies.SequenceEqual(b.Frequencies);

        private static string Joined(string scene, string pair) => scene.Length > 0 && pair.Length > 0 ? $"{scene}: {pair}" : scene + pair;

        private static ParameterGoo.Content Merged(List<ParameterGoo.Content> group)
        {
            var scenes = group.Select(p => p.Scene).Distinct().Skip(1).Any();
            var pairs = group.Select(p => p.Pair).Distinct().Skip(1).Any();
            var shared = Joined(scenes ? "" : group[0].Scene, pairs ? "" : group[0].Pair);
            var title = shared.Length == 0 ? group[0].Title : $"{group[0].Title} - {shared}";
            if (group.Count == 1)
                return group[0] with { Title = title };
            var labels = Numbered(group.Select(p => Joined(scenes ? p.Scene : "", pairs ? p.Pair : "")).ToList());
            var values = new List<double[]>();
            var channels = new List<string>();
            var overalls = new List<double?>();
            for (var i = 0; i < group.Count; i++)
            {
                var p = group[i];
                for (var c = 0; c < p.Values.Length; c++)
                {
                    values.Add(p.Values[c]);
                    channels.Add(labels[i] + (p.Values.Length > 1 ? " " + (c < p.Channels.Length ? p.Channels[c] : $"channel {c}") : ""));
                    overalls.Add(p.Overall);
                }
            }
            return group[0] with
            {
                Title = title, Values = values.ToArray(), Channels = channels.ToArray(), Overall = null, Overalls = overalls.ToArray(), Scene = "", Pair = "",
            };
        }

        /// <summary>Equal labels numbered in order, "carpet (1)", "carpet (2)"; an empty label is its number alone.</summary>
        private static List<string> Numbered(List<string> labels) => labels.Select((label, i) =>
        {
            var n = labels.Take(i).Count(l => l == label) + 1;
            if (label.Length == 0)
                return n.ToString(System.Globalization.CultureInfo.InvariantCulture);
            return labels.Count(l => l == label) == 1 ? label : $"{label} ({n})";
        }).ToList();

        /// <summary>"All" and the band parameters among <paramref name="present"/>, in <see cref="Names"/> order.</summary>
        public static (string[] values, string[] labels) OptionsFor(IReadOnlyCollection<string> present)
        {
            var names = Names.Where(present.Contains).ToArray();
            return (new[] { "all" }.Concat(names).ToArray(), new[] { "All" }.Concat(names).ToArray());
        }
    }

    /// <summary>Plot 2D: a chart per parameter on the wire, the one chosen on its body or all, drawn on its body (no geometry in Rhino).</summary>
    public sealed class Plot2DComponent : ComponentBase
    {
        private readonly List<ParameterGoo.Content> _charts = new();

        public Plot2DComponent() : base("CA_Plot_2D") { }
        protected override string SpecKey => "CA_Plot_2D";
        public override Guid ComponentGuid => new Guid("ddca21b5-bcc8-5806-85f8-fc0a45ced2e5");

        protected override IGH_Param? CreateParam(PortSpec port, bool input) => input && port.Name == "data" ? new Param_Parameter() : null;

        public override IReadOnlyList<Control> Controls { get; } = new Control[] { new DropdownControl("select", PlotSelection.Options, "T30", PlotSelection.Labels, "Select parameter", PlotSelection.MenuLabels) };

        public override void CreateAttributes() => m_attributes = new Plot2DUi(this);

        /// <summary>The parameters of the last solution, a chart each.</summary>
        public IReadOnlyList<ParameterGoo.Content> Charts => _charts;

        private bool _hasParameter;
        private readonly HashSet<string> _connected = new();

        /// <summary>"All" and the parameters of the connected data; every parameter while the data hold none.</summary>
        public override (string[] values, string[] labels) OptionsOf(DropdownControl dropdown) =>
            dropdown.Port == "select" && _hasParameter ? PlotSelection.OptionsFor(_connected) : base.OptionsOf(dropdown);

        protected override bool IsOption(string name, string value) => name == "select" ? value.Length > 0 : base.IsOption(name, value);

        /// <summary>The parameter's dropdown rests while the data hold no parameter: only curves, which are charted whichever is chosen.</summary>
        public override bool ControlEnabled(string port) => port != "select" || _hasParameter;

        /// <summary>The size of one chart, saved with the component.</summary>
        public SizeF ChartSize { get; set; } = new(396, 220);

        protected override void BeforeSolveInstance()
        {
            _charts.Clear();
            _hasParameter = false;
            _connected.Clear();
            base.BeforeSolveInstance();
        }

        protected override void Solve(IGH_DataAccess access)
        {
            access.GetDataTree("data", out GH_Structure<ParameterGoo> tree);
            var data = (tree?.FlattenData() ?? new List<ParameterGoo>()).Where(p => p?.Value != null).Select(p => p.Value).ToList();
            if (data.Count == 0)
            {
                WarnMissing("data");
                return;
            }
            _hasParameter = !data.All(PlotSelection.IsCurve);
            _connected.UnionWith(data.Where(p => !PlotSelection.IsCurve(p)).Select(p => p.Name));
            _charts.AddRange(PlotSelection.Overlay(PlotSelection.Select(data, Text(access, "select"), Warn)));
        }

        protected override void AfterSolveInstance()
        {
            base.AfterSolveInstance();
            Attributes?.ExpireLayout();
        }

        public override bool Write(GH_IWriter writer)
        {
            writer.SetDouble("chart_width", ChartSize.Width);
            writer.SetDouble("chart_height", ChartSize.Height);
            return base.Write(writer);
        }

        public override bool Read(GH_IReader reader)
        {
            if (reader.ItemExists("chart_width") && reader.ItemExists("chart_height"))
                ChartSize = new SizeF((float)reader.GetDouble("chart_width"), (float)reader.GetDouble("chart_height"));
            return base.Read(reader);
        }
    }
}
