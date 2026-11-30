using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Linq;
using Grasshopper.GUI;
using Grasshopper.GUI.Canvas;
using Grasshopper.Kernel;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>Draws charts with GDI+: bars, lines per channel, ticks, titles.</summary>
    internal static class ChartPainter
    {
        private static readonly Color[] ChannelColors =
        {
            Color.FromArgb(31, 119, 180), Color.FromArgb(214, 39, 40), Color.FromArgb(44, 160, 44), Color.FromArgb(148, 103, 189),
            Color.FromArgb(255, 127, 14), Color.FromArgb(140, 86, 75), Color.FromArgb(227, 119, 194), Color.FromArgb(127, 127, 127),
            Color.FromArgb(188, 189, 34), Color.FromArgb(23, 190, 207),
        };

        private const float DotRadius = 2.5f;
        private const int Supersample = 4;
        private static readonly Dictionary<string, Bitmap> Upward = new();

        /// <summary>
        /// <paramref name="text"/> reading upwards, as an image at four times its size. Drawn level and turned pixel by pixel:
        /// rotated text and Bitmap.RotateFlip do not render alike on Windows and macOS.
        /// </summary>
        private static Bitmap UpwardText(string text, Font font)
        {
            lock (Upward)
            {
                if (Upward.TryGetValue(text, out var known))
                    return known;
                using var large = new Font(font.FontFamily, font.Size * Supersample, font.Style);
                SizeF size;
                using (var probe = new Bitmap(1, 1))
                using (var measure = Graphics.FromImage(probe))
                    size = measure.MeasureString(text, large);
                var image = new Bitmap(Math.Max((int)Math.Ceiling(size.Width), 1), Math.Max((int)Math.Ceiling(size.Height), 1));
                using (var g = Graphics.FromImage(image))
                {
                    g.Clear(Color.Transparent);
                    g.TextRenderingHint = System.Drawing.Text.TextRenderingHint.AntiAlias;
                    g.DrawString(text, large, Brushes.Black, 0, 0);
                }
                var pixels = new int[image.Width * image.Height];
                for (var y = 0; y < image.Height; y++)
                    for (var x = 0; x < image.Width; x++)
                        pixels[y * image.Width + x] = image.GetPixel(x, y).ToArgb();
                var turnedPixels = ChartLayout.TurnUpward(image.Width, image.Height, pixels);
                var turned = new Bitmap(image.Height, image.Width);
                for (var y = 0; y < turned.Height; y++)
                    for (var x = 0; x < turned.Width; x++)
                        turned.SetPixel(x, y, Color.FromArgb(turnedPixels[y * turned.Width + x]));
                image.Dispose();
                image = turned;
                if (Upward.Count > 64)
                {
                    foreach (var old in Upward.Values)
                        old.Dispose();
                    Upward.Clear();
                }
                Upward[text] = image;
                return image;
            }
        }

        /// <summary>The font of the ticks and the axis titles.</summary>
        public static readonly Font Small = new(FontFamily.GenericSansSerif, 6f);

        /// <summary>The chart in <paramref name="area"/>, its left margin fitted to the y title and the tick labels.</summary>
        public static Chart Fitted(ParameterGoo.Content content, RectangleF area)
        {
            var first = ChartLayout.Build(content, area);
            var left = ChartLayout.LeftMargin(TicksWidth(first), TitleSize(first.YTitle).Height);
            return ChartLayout.Build(content, area, left: left);
        }

        public static float TicksWidth(Chart chart) => chart.YTicks.Select(t => GH_FontServer.StringWidth(t.Text, Small)).DefaultIfEmpty(0).Max();

        public static SizeF TitleSize(string title) => title.Length == 0 ? SizeF.Empty : GH_FontServer.MeasureString(title, Small);

        public static void Draw(Graphics g, Chart chart, RectangleF area)
        {
            var font = Small;
            using var bold = new Font(FontFamily.GenericSansSerif, 7f, FontStyle.Bold);
            g.FillRectangle(Brushes.White, area);
            g.DrawString(chart.Title, bold, Brushes.Black, area.Left + ChartLayout.Left, area.Top + 3);
            if (chart.Overall != null)
            {
                var size = g.MeasureString(chart.Overall, font);
                g.DrawString(chart.Overall, font, Brushes.DimGray, area.Right - ChartLayout.Right - size.Width, area.Top + 4);
            }
            var plot = chart.Plot;
            Axes(g, plot, chart.YTicks.Select(t => (t.Y, t.Text)), chart.XTicks.Select(t => (t.X, t.Text)), compact: false);
            if (chart.ZeroY is float zero)
                g.DrawLine(Pens.Gray, plot.Left, zero, plot.Right, zero);
            var state = g.SmoothingMode;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            for (var c = 0; c < chart.Lines.Count; c++)
            {
                var color = ChannelColors[c % ChannelColors.Length];
                var runs = ChartLayout.Runs(chart.Lines[c]);
                // bevelled: the mitre of a sharp peak would reach past its value, and past the plot
                using (var pen = new Pen(color, chart.Dots ? 1.5f : 1) { LineJoin = System.Drawing.Drawing2D.LineJoin.Bevel })
                    foreach (var run in runs.Where(r => r.Length > 1))
                        g.DrawLines(pen, run);
                if (chart.Dots)
                    using (var dot = new SolidBrush(color))
                        foreach (var point in runs.SelectMany(r => r))
                            g.FillEllipse(dot, point.X - DotRadius, point.Y - DotRadius, 2 * DotRadius, 2 * DotRadius);
            }
            g.SmoothingMode = state;
            var x = g.MeasureString(chart.XTitle, font);
            g.DrawString(chart.XTitle, font, Brushes.Black, plot.Left + plot.Width / 2 - x.Width / 2, area.Bottom - x.Height - 1);
            if (chart.YTitle.Length > 0)
                g.DrawImage(UpwardText(chart.YTitle, font), ChartLayout.YTitleBox(area, plot, TitleSize(chart.YTitle), TicksWidth(chart)));
            if (chart.Lines.Count > 1)
            {
                var labels = chart.Legend.Take(chart.Lines.Count).ToList();
                var sizes = labels.Select(l => g.MeasureString(l, font)).ToList();
                var (corners, shown) = ChartLayout.Legend(plot, sizes);
                var more = shown < labels.Count ? $"+{labels.Count - shown} more" : null;
                var moreSize = more == null ? SizeF.Empty : g.MeasureString(more, font);
                var clip = g.Clip;
                g.SetClip(plot);
                if (shown > 0 || more != null)
                {
                    var left = Math.Min(shown > 0 ? corners.Min(p => p.X) : plot.Right, plot.Right - 3 - moreSize.Width);
                    var top = plot.Top + 3;
                    var height = sizes.Take(shown).Sum(s => s.Height) + moreSize.Height;
                    using var backing = new SolidBrush(Color.FromArgb(220, Color.White));
                    g.FillRectangle(backing, left, top, plot.Right - 3 - left, height);
                }
                for (var c = 0; c < shown; c++)
                    using (var brush = new SolidBrush(ChannelColors[c % ChannelColors.Length]))
                        g.DrawString(labels[c], font, brush, corners[c]);
                if (more != null)
                    g.DrawString(more, font, Brushes.DimGray, plot.Right - 3 - moreSize.Width, plot.Top + 3 + sizes.Take(shown).Sum(s => s.Height));
                g.Clip = clip;
            }
        }

        /// <summary>The font of the compact chart's labels.</summary>
        public static readonly Font Tiny = new(FontFamily.GenericSansSerif, 5f);

        /// <summary>
        /// A chart's axes: a grid line and label per value, the labels below the plot (with a tick each unless
        /// <paramref name="compact"/>), and the plot's frame; in <see cref="Tiny"/> when compact, else in <see cref="Small"/>.
        /// </summary>
        public static void Axes(Graphics g, RectangleF plot, IEnumerable<(float y, string text)> values, IEnumerable<(float x, string text)> below, bool compact)
        {
            var font = compact ? Tiny : Small;
            using (var grid = new Pen(Color.FromArgb(230, 230, 230)))
                foreach (var (y, text) in values)
                {
                    g.DrawLine(grid, plot.Left, y, plot.Right, y);
                    var size = g.MeasureString(text, font);
                    g.DrawString(text, font, Brushes.DimGray, plot.Left - size.Width - ChartLayout.TickGap + (compact ? 2 : 0), y - size.Height / 2);
                }
            foreach (var (x, text) in below)
            {
                if (!compact)
                    g.DrawLine(Pens.Gray, x, plot.Bottom, x, plot.Bottom + 3);
                var size = g.MeasureString(text, font);
                g.DrawString(text, font, Brushes.DimGray, x - size.Width / 2, plot.Bottom + (compact ? 1 : 3));
            }
            g.DrawRectangle(Pens.Gray, plot.X, plot.Y, plot.Width, plot.Height);
        }
    }

    /// <summary>Plot 2D's body: one chart per parameter, stacked, resized by the corner grip, values in the tooltip.</summary>
    public sealed class Plot2DUi : ComponentUi
    {
        private readonly Dictionary<(ParameterGoo.Content, RectangleF), Chart> _cache = new();
        private bool _resizing;
        private RectangleF _box;

        public Plot2DUi(Plot2DComponent owner) : base(owner) { }

        private Plot2DComponent Plot => (Plot2DComponent)Owner;

        private int Count => Math.Max(Plot.Charts.Count, 1);

        protected override float ExtraHeight => Plot2DLayout.BodyHeight(Plot.Charts.Count, Plot.ChartSize);

        protected override float ControlColumn(RectangleF box)
        {
            _box = box;
            return Plot2DLayout.SelectColumn(box, Plot.ChartSize);
        }

        protected override RectangleF ArrangedIn(RectangleF area) => Plot2DLayout.SelectArea(area);

        private RectangleF Body => new(Bounds.X, Bounds.Bottom - ExtraHeight, Bounds.Width, ExtraHeight);

        private RectangleF Slot(int i) => Plot2DLayout.Slot(Body, i, Plot.ChartSize);

        private bool _saving;

        private Chart ChartOf(int i)
        {
            var area = Slot(i);
            var key = (Plot.Charts[i], area);
            if (!_cache.TryGetValue(key, out var chart))
            {
                if (_cache.Count > 64)
                    _cache.Clear();
                _cache[key] = chart = ChartPainter.Fitted(Plot.Charts[i], area);
            }
            return chart;
        }

        protected override void RenderExtra(GH_Canvas canvas, Graphics g)
        {
            if (Plot.Charts.Count == 0)
            {
                using var font = new Font(FontFamily.GenericSansSerif, 7f);
                g.FillRectangle(Brushes.White, Slot(0));
                g.DrawString("connect a parameter, or the time or frequency output of Analyse Impulse Response", font, Brushes.Gray, Slot(0));
            }
            DrawDescription(g);
            for (var i = 0; i < Plot.Charts.Count; i++)
                ChartPainter.Draw(g, ChartOf(i), Slot(i));
            Painter.Capsule(g, Plot2DLayout.SaveButton(Body), Plot.Charts.Count == 0 ? GH_Palette.Hidden : _saving ? GH_Palette.Grey : GH_Palette.Black,
                "Save", Selected, Owner.Locked);
            Painter.DrawGrip(g, Body);
        }

        private static readonly Font DescriptionFont = new(FontFamily.GenericSansSerif, 9f);

        private void DrawDescription(Graphics g)
        {
            var area = Plot2DLayout.DescriptionArea(ControlArea);
            var text = PlotSelection.Description(Plot.Choice("select"));
            if (area.Width < 20 || text.Length == 0)
                return;
            using var format = new StringFormat { Trimming = StringTrimming.EllipsisWord, FormatFlags = StringFormatFlags.LineLimit };
            using var brush = new SolidBrush(Plot.ControlEnabled("select") ? Color.DimGray : Color.Silver);
            g.DrawString(text, DescriptionFont, brush, area, format);
        }

        protected override GH_ObjectResponse? RespondToExtraMouseDown(GH_Canvas sender, GH_CanvasMouseEvent e)
        {
            var body = Body;
            var p = e.CanvasLocation;
            if (Plot.Charts.Count > 0 && Plot2DLayout.SaveButton(body).Contains(p))
            {
                _saving = true;
                sender.Invalidate();
                return GH_ObjectResponse.Capture;
            }
            if (!Painter.OnGrip(body, p))
                return null;
            _resizing = true;
            return GH_ObjectResponse.Capture;
        }

        public override GH_ObjectResponse RespondToMouseMove(GH_Canvas sender, GH_CanvasMouseEvent e)
        {
            if (!_resizing)
                return base.RespondToMouseMove(sender, e);
            // the width follows the mouse, the height keeps the chart's aspect ratio: a resize does not distort the charts
            Plot.ChartSize = Plot2DLayout.Resize(Plot.ChartSize, e.CanvasLocation.X - Bounds.X, Plot2DLayout.MinChartWidth(_box));
            ExpireLayout();
            sender.Invalidate();
            return GH_ObjectResponse.Handled;
        }

        public override GH_ObjectResponse RespondToMouseUp(GH_Canvas sender, GH_CanvasMouseEvent e)
        {
            if (_saving)
            {
                _saving = false;
                sender.Invalidate();
                if (Plot2DLayout.SaveButton(Body).Contains(e.CanvasLocation))
                    SaveCharts();
                return GH_ObjectResponse.Release;
            }
            if (!_resizing)
                return base.RespondToMouseUp(sender, e);
            _resizing = false;
            return GH_ObjectResponse.Release;
        }

        private const int SaveScale = 3;

        /// <summary>Save the charts, stacked as on the body, as one PNG at three times their size, where a dialog asks.</summary>
        private void SaveCharts()
        {
            if (Plot.Charts.Count == 0)
                return;
            var dialog = new Eto.Forms.SaveFileDialog { Title = "Save plot", FileName = Plot2DLayout.FileName(Plot.Charts[0].Title) };
            dialog.Filters.Add(new Eto.Forms.FileFilter("PNG image", ".png"));
            if (dialog.ShowDialog(Rhino.UI.RhinoEtoApp.MainWindow) != Eto.Forms.DialogResult.Ok || string.IsNullOrEmpty(dialog.FileName))
                return;
            var path = dialog.FileName.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ? dialog.FileName : dialog.FileName + ".png";
            var size = Plot.ChartSize;
            var page = new RectangleF(0, 0, size.Width, Plot.Charts.Count * size.Height + Plot2DLayout.SaveRow);
            using var image = new Bitmap((int)Math.Ceiling(size.Width * SaveScale), (int)Math.Ceiling(Plot.Charts.Count * size.Height * SaveScale));
            using (var g = Graphics.FromImage(image))
            {
                g.Clear(Color.White);
                g.ScaleTransform(SaveScale, SaveScale);
                for (var i = 0; i < Plot.Charts.Count; i++)
                {
                    var area = Plot2DLayout.Slot(page, i, size);
                    ChartPainter.Draw(g, ChartPainter.Fitted(Plot.Charts[i], area), area);
                }
            }
            image.Save(path, System.Drawing.Imaging.ImageFormat.Png);
        }

        private (Chart chart, string? readout)? Under(PointF point)
        {
            for (var i = 0; i < Plot.Charts.Count; i++)
                if (Slot(i).Contains(point))
                {
                    var chart = ChartOf(i);
                    return (chart, ChartLayout.Readout(chart, point));
                }
            return null;
        }

        public override bool IsTooltipRegion(PointF canvasPoint) => Under(canvasPoint)?.readout != null || base.IsTooltipRegion(canvasPoint);

        public override void SetupTooltip(PointF canvasPoint, GH_TooltipDisplayEventArgs e)
        {
            if (Under(canvasPoint) is { readout: { } readout } under)
            {
                e.Title = under.chart.Title;
                e.Text = readout;
                e.Description = "";
                return;
            }
            base.SetupTooltip(canvasPoint, e);
        }
    }
}
