using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.Linq;
using Rhino.Display;
using Rhino.DocObjects;
using Rhino.Geometry;

namespace CompasAcoustics.Grasshopper
{
    /// <summary>A text of the legend: it starts at <paramref name="At"/>, centred on its height or, <paramref name="Above"/>, standing on it.</summary>
    public sealed record LegendText(string Text, Point3d At, bool Above = false);

    /// <summary>
    /// The colour bar of Visualise Energy Map, in the plane of the map, centred along the right edge of the smallest
    /// rectangle around it: seen from above for a floor, from the side of its normal for a wall. It has the same size on
    /// every map.
    /// </summary>
    public sealed class EnergyMapLegend
    {
        /// <summary>The distance from the map, as a fraction of the rectangle's shorter side.</summary>
        private const double Gap = 0.1;

        /// <summary>The sizes, in metres.</summary>
        private const double Length = 4.0;
        private const double Width = 0.3;
        public const double TextHeight = 0.3;

        /// <summary>The closest a step comes to an end of the bar, in text heights.</summary>
        private const double Apart = 1.5;

        /// <summary>The width of a character that <see cref="Extent"/> keeps free, in text heights.</summary>
        private const double CharacterWidth = 1.0;

        /// <summary>A rectangle along the world axes is kept up to this factor of the smallest one's area (a disc's are all alike).</summary>
        private const double Aligned = 1.01;

        private readonly List<Point3d> _corners = new();
        private readonly List<Color> _colours = new();
        private readonly List<int[]> _faces = new();
        private readonly List<Line> _lines = new();
        private readonly List<LegendText> _texts = new();
        private readonly Point3d _origin;

        /// <summary>The directions of the rectangle's width and height, and the side the legend is read from.</summary>
        public Vector3d X { get; }
        public Vector3d Y { get; }
        public Vector3d Normal { get; }

        /// <summary>The boxes' corners, two per row from the bottom up, with their colours; Rhino blends the colours between.</summary>
        public IReadOnlyList<Point3d> Corners => _corners;
        public IReadOnlyList<Color> Colours => _colours;
        public IReadOnlyList<int[]> Faces => _faces;

        /// <summary>The boxes' outlines and the ticks.</summary>
        public IReadOnlyList<Line> Lines => _lines;

        /// <summary>The title, the numbers from the lowest up, and the grey box's text.</summary>
        public IReadOnlyList<LegendText> Texts => _texts;

        /// <summary>Points around everything drawn.</summary>
        public IReadOnlyList<Point3d> Extent { get; }

        /// <summary>
        /// The legend of a map of <paramref name="levels"/> (NaN outside the room) coloured from <paramref name="low"/> to
        /// <paramref name="high"/>; null for a map without an area or that no energy reaches.
        /// </summary>
        public static EnergyMapLegend? Create(IReadOnlyList<Point3d> vertices, IReadOnlyList<int[]> faces, IReadOnlyList<double> levels,
            double low, double high, string title)
        {
            if (faces.Count == 0 || levels.All(double.IsNegativeInfinity))
                return null;
            var normal = NormalOf(vertices, faces);
            var (x, y) = Axes(normal);
            var used = faces.SelectMany(f => f).Distinct().Select(i => vertices[i] - Point3d.Origin).ToArray();
            var angle = SmallestRectangle(used.Select(p => (p * x, p * y)).ToArray());
            (x, y) = (Math.Cos(angle) * x + Math.Sin(angle) * y, Math.Cos(angle) * y - Math.Sin(angle) * x);
            var (left, right) = (used.Min(p => p * x), used.Max(p => p * x));
            var (bottom, top) = (used.Min(p => p * y), used.Max(p => p * y));
            var side = Math.Min(right - left, top - bottom);
            // relative: single-precision corners leave a flat line a width
            if (side <= 1e-6 * Math.Max(right - left, top - bottom))
                return null;
            // off the surface as the map is, through its lowest point where it is not flat
            var middle = Point3d.Origin + (right + Gap * side) * x + ((bottom + top) / 2) * y
                + (used.Min(p => p * normal) + EnergyMapColours.Lift) * normal;
            return new EnergyMapLegend(middle, x, y, normal, levels, low, high, title);
        }

        /// <param name="middle">The middle of the left side of the bar, or of the one box there is without a bar.</param>
        private EnergyMapLegend(Point3d middle, Vector3d x, Vector3d y, Vector3d normal, IReadOnlyList<double> levels, double low, double high, string title)
        {
            var any = levels.Any(double.IsFinite);
            var scaled = any && high > low;
            double labels = Width + TextHeight, top = scaled ? Length : Width, bottom = 0.0;
            (_origin, X, Y, Normal) = (middle - top / 2 * y, x, y, normal);
            if (any)
            {
                // the hue runs over four sixths of its circle, and in each the colour is linear: five rows give the scale exactly
                var rows = scaled ? new[] { 0.0, 0.25, 0.5, 0.75, 1.0 } : new[] { 0.0, 1.0 };
                Box(rows.Select(t => (t * top, EnergyMapColours.Of(low + t * (high - low), low, high))).ToArray());
                _texts.Add(new LegendText(title, At(0, top + TextHeight), Above: true));
                foreach (var (value, text) in scaled ? Numbers(levels, low, high, Apart * TextHeight / top) : new[] { (low, Below(levels, low) + End(low)) })
                {
                    var v = scaled ? top * (value - low) / (high - low) : top / 2;
                    _lines.Add(new Line(At(Width, v), At(Width + TextHeight / 2, v)));
                    _texts.Add(new LegendText(text, At(labels, v)));
                }
                top += 2 * TextHeight;
            }
            if (levels.Any(double.IsNaN))
            {
                // a box's width below the bar, or alone in its place
                bottom = any ? -2 * Width : 0.0;
                Box(new[] { (bottom, EnergyMapColours.Outside), (bottom + Width, EnergyMapColours.Outside) });
                _texts.Add(new LegendText("outside", At(labels, bottom + Width / 2)));
            }
            var end = labels + CharacterWidth * TextHeight * _texts.Select(t => t.Text.Length).DefaultIfEmpty(0).Max();
            Extent = new[] { At(0, bottom - TextHeight), At(end, bottom - TextHeight), At(end, top + TextHeight), At(0, top + TextHeight) };
        }

        private Point3d At(double u, double v) => _origin + u * X + v * Y;

        private void Box((double v, Color colour)[] rows)
        {
            var first = _corners.Count;
            foreach (var (v, colour) in rows)
            {
                _corners.AddRange(new[] { At(0, v), At(Width, v) });
                _colours.AddRange(new[] { colour, colour });
            }
            for (var i = first; i + 3 < _corners.Count; i += 2)
                _faces.Add(new[] { i, i + 1, i + 3, i + 2 });
            var outline = new[] { _corners[first], _corners[first + 1], _corners[^1], _corners[^2] };
            for (var i = 0; i < 4; i++)
                _lines.Add(new Line(outline[i], outline[(i + 1) % 4]));
        }

        private static string End(double value, int decimals = 1) => value.ToString("F" + decimals, CultureInfo.InvariantCulture);

        private static string Below(IReadOnlyList<double> levels, double low) => levels.Any(v => v < low) ? "<= " : "";

        /// <summary>The ends, marked where levels go past them, and the round steps at least <paramref name="apart"/> of the bar from both.</summary>
        private static IEnumerable<(double value, string text)> Numbers(IReadOnlyList<double> levels, double low, double high, double apart)
        {
            var margin = apart * (high - low);
            // one decimal, or as many as keep an end's rounding within its distance to the nearest step, so that the numbers rise
            var decimals = Math.Clamp((int)Math.Floor(-Math.Log10(2 * margin)) + 1, 1, 15);
            yield return (low, Below(levels, low) + End(low, decimals));
            foreach (var step in Ticks.Linear(low, high, out var integral).Where(v => v - low >= margin && high - v >= margin))
                yield return (step, Ticks.Label(step, integral));
            yield return (high, (levels.Any(v => v > high) ? ">= " : "") + End(high, decimals));
        }

        /// <summary>
        /// The mean normal by area, each face's turned as the map's lift is (<see cref="EnergyMapColours.Offset"/>: upward on a
        /// floor or ceiling, as wound on a wall). Where they cancel, that of faces parallel but for their winding, with the
        /// largest face's side; else upward. A mean nearer the vertical is turned upward.
        /// </summary>
        private static Vector3d NormalOf(IReadOnlyList<Point3d> vertices, IEnumerable<int[]> faces)
        {
            var normals = faces.Select(face =>
            {
                var corners = face.Select(v => vertices[v]).ToArray();
                return PreviewGeometry.Newell(corners).Length * EnergyMapColours.Offset(corners) / EnergyMapColours.Lift;
            }).ToArray();
            static Vector3d Sum(IEnumerable<Vector3d> vectors) => vectors.Aggregate(Vector3d.Zero, (sum, n) => sum + n);
            var total = normals.Sum(n => n.Length);
            var mean = Sum(normals);
            if (mean.Length <= 0.1 * total)
            {
                var largest = normals.MaxBy(n => n.Length);
                mean = Sum(normals.Select(n => n * largest < 0 ? -n : n));
                if (mean.Length <= 0.9 * total)
                    return new Vector3d(0, 0, 1);
            }
            mean /= mean.Length;
            return mean.Z < -0.5 ? -mean : mean;
        }

        /// <summary>The plane's directions right and up: up is world y on a floor (as in the Top view), world z on a wall.</summary>
        private static (Vector3d x, Vector3d y) Axes(Vector3d normal)
        {
            var up = Math.Abs(normal.Z) > 0.5 ? new Vector3d(0, 1, 0) : new Vector3d(0, 0, 1);
            up -= up * normal * normal;
            up /= up.Length;
            return (Vector3d.CrossProduct(up, normal), up);
        }

        /// <summary>The angle of the smallest rectangle around the points, within 45 degrees of the axes: it has a side along an edge of their convex hull.</summary>
        private static double SmallestRectangle((double x, double y)[] points)
        {
            var hull = Hull(points);
            double Area(double angle)
            {
                var (cos, sin) = (Math.Cos(angle), Math.Sin(angle));
                var along = hull.Select(p => cos * p.x + sin * p.y).ToArray();
                var across = hull.Select(p => cos * p.y - sin * p.x).ToArray();
                return (along.Max() - along.Min()) * (across.Max() - across.Min());
            }
            var edges = hull.Select((p, i) =>
            {
                var q = hull[(i + 1) % hull.Count];
                var angle = Math.Atan2(q.y - p.y, q.x - p.x);
                return angle - Math.Round(angle / (Math.PI / 2)) * (Math.PI / 2);
            });
            var smallest = edges.Select(angle => (angle, area: Area(angle))).MinBy(a => a.area);
            return Area(0.0) <= Aligned * smallest.area ? 0.0 : smallest.angle;
        }

        /// <summary>The convex hull, by Andrew's monotone chain.</summary>
        private static List<(double x, double y)> Hull((double x, double y)[] points)
        {
            var sorted = points.Distinct().OrderBy(p => p.x).ThenBy(p => p.y).ToArray();
            if (sorted.Length < 3)
                return sorted.ToList();
            List<(double x, double y)> Chain(IEnumerable<(double x, double y)> ordered)
            {
                var chain = new List<(double x, double y)>();
                foreach (var p in ordered)
                {
                    while (chain.Count > 1 && (chain[^1].x - chain[^2].x) * (p.y - chain[^2].y) <= (chain[^1].y - chain[^2].y) * (p.x - chain[^2].x))
                        chain.RemoveAt(chain.Count - 1);
                    chain.Add(p);
                }
                chain.RemoveAt(chain.Count - 1);
                return chain;
            }
            var hull = Chain(sorted);
            hull.AddRange(Chain(Enumerable.Reverse(sorted)));
            return hull;
        }

        /// <summary>The title of the levels of <paramref name="band"/>, or of the A-weighted ones (null).</summary>
        public static string Title(string? band) => band == null ? "dB(A)" : $"SPL {band} [dB]";

        /// <summary>The colour of the text and lines that reads on <paramref name="background"/>.</summary>
        public static Color Ink(Color background) => background.GetBrightness() > 0.5 ? Color.Black : Color.White;

        /// <summary>The text's directions seen from the side <paramref name="toCamera"/> points to: from behind they are turned, so that it is not mirrored.</summary>
        public (Vector3d X, Vector3d Y, TextHorizontalAlignment Alignment) TextAxes(Vector3d toCamera)
        {
            var behind = toCamera * Normal < 0;
            return (behind ? -X : X, Y, behind ? TextHorizontalAlignment.Right : TextHorizontalAlignment.Left);
        }

        private Mesh? _mesh;

        private Mesh ToMesh()
        {
            var mesh = new Mesh();
            for (var i = 0; i < _corners.Count; i++)
            {
                mesh.Vertices.Add(_corners[i]);
                mesh.VertexColors.Add(_colours[i]);
            }
            foreach (var face in _faces)
                mesh.Faces.AddFace(face[0], face[1], face[2], face[3]);
            mesh.Normals.ComputeNormals();
            return mesh;
        }

        internal void Draw(DisplayPipeline pipeline)
        {
            pipeline.DrawMeshFalseColors(_mesh ??= ToMesh());
            var ink = Ink(Rhino.ApplicationSettings.AppearanceSettings.ViewportBackgroundColor);
            pipeline.DrawLines(_lines, ink, 1);
            var viewport = pipeline.Viewport;
            var (x, y, alignment) = TextAxes(viewport.IsParallelProjection ? -viewport.CameraDirection : viewport.CameraLocation - _origin);
            foreach (var text in _texts)
                pipeline.Draw3dText(text.Text, ink, new Plane(text.At, x, y), TextHeight, "Arial", false, false,
                    alignment,
                    text.Above ? TextVerticalAlignment.Bottom : TextVerticalAlignment.Middle);
        }
    }
}
