using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.Linq;
using Rhino.DocObjects;
using Rhino.Geometry;
using Xunit;

namespace CompasAcoustics.Grasshopper.Tests
{
    public class EnergyMapLegendTests
    {
        private static readonly int[][] OneQuad = { new[] { 0, 1, 2, 3 } };

        private static Point3d[] Floor(double width, double depth, double z = 1.2) =>
            new[] { new Point3d(0, 0, z), new Point3d(width, 0, z), new Point3d(width, depth, z), new Point3d(0, depth, z) };

        private static EnergyMapLegend Legend(Point3d[] vertices, double[]? levels = null, double low = 61.3, double high = 68.9, int[][]? faces = null) =>
            EnergyMapLegend.Create(vertices, faces ?? OneQuad, levels ?? new[] { 61.3, 68.9 }, low, high, "dB(A)")!;

        private static string[] Labels(EnergyMapLegend legend) => legend.Texts.Select(t => t.Text).ToArray();

        private static void Near(Point3d expected, Point3d actual) => Assert.Equal(0.0, expected.DistanceTo(actual), 6);

        private static void Near(Vector3d expected, Vector3d actual) => Assert.Equal(0.0, (expected - actual).Length, 6);

        [Fact]
        public void OnAFloor_TheBarIsCentredAlongTheRightEdge_OutsideTheMap()
        {
            var legend = Legend(Floor(10, 6));
            Near(new Vector3d(1, 0, 0), legend.X);
            Near(new Vector3d(0, 1, 0), legend.Y);
            Near(new Vector3d(0, 0, 1), legend.Normal);
            var z = 1.2 + EnergyMapColours.Lift;
            // the gap is 10 % of the shorter side, 6 m; the bar is 0.3 by 4 m
            Near(new Point3d(10.6, 1, z), legend.Corners[0]);
            Near(new Point3d(10.9, 1, z), legend.Corners[1]);
            Assert.Equal(5.0, legend.Corners.Max(c => c.Y), 9);
            Assert.All(legend.Corners, c => Assert.Equal(z, c.Z, 9));
            Assert.All(legend.Texts, t => Assert.True(t.At.X >= 10.6 - 1e-9));
        }

        [Fact]
        public void AFloorWoundDownward_OrWithMixedWindings_GivesTheSameLegend()
        {
            var up = Legend(Floor(10, 6));
            var down = Legend(Floor(10, 6), faces: new[] { new[] { 3, 2, 1, 0 } });
            var mixed = Legend(Floor(10, 6), faces: new[] { new[] { 0, 1, 2 }, new[] { 0, 3, 2 } });
            Assert.Equal(up.Corners, down.Corners);
            Assert.Equal(up.Corners, mixed.Corners);
        }

        [Theory]
        [InlineData(30.0)]
        [InlineData(-20.0)]
        public void InARotatedRoom_TheLegendTurnsWithTheMap(double degrees)
        {
            var (cos, sin) = (Math.Cos(degrees * Math.PI / 180), Math.Sin(degrees * Math.PI / 180));
            var turned = Floor(10, 6).Select(p => new Point3d(cos * p.X - sin * p.Y, sin * p.X + cos * p.Y, p.Z)).ToArray();
            var legend = Legend(turned);
            Near(new Vector3d(cos, sin, 0), legend.X);
            Near(new Point3d(10.6 * cos - sin, 10.6 * sin + cos, 1.2 + EnergyMapColours.Lift), legend.Corners[0]);
        }

        [Fact]
        public void ADisc_WhoseRectanglesAreAllAlike_KeepsToTheWorldAxes()
        {
            var disc = Enumerable.Range(0, 37).Select(i => new Point3d(3 * Math.Cos(i * Math.PI / 18.5 + 0.1), 3 * Math.Sin(i * Math.PI / 18.5 + 0.1), 0)).ToArray();
            var faces = Enumerable.Range(1, 35).Select(i => new[] { 0, i, i + 1 }).ToArray();
            Near(new Vector3d(1, 0, 0), Legend(disc, faces: faces).X);
        }

        [Fact]
        public void OnAWall_TheBarStandsOnTheRight_SeenFromTheSideOfItsNormal()
        {
            // the normal of this winding is -y: seen from there, looking along +y, the right is +x
            var wall = new[] { new Point3d(0, 0, 0), new Point3d(5, 0, 0), new Point3d(5, 0, 3), new Point3d(0, 0, 3) };
            var front = Legend(wall);
            Near(new Vector3d(0, -1, 0), front.Normal);
            Near(new Vector3d(0, 0, 1), front.Y);
            Near(new Point3d(5.3, -EnergyMapColours.Lift, -0.5), front.Corners[0]);
            var back = Legend(wall, faces: new[] { new[] { 3, 2, 1, 0 } });
            Near(new Vector3d(0, 1, 0), back.Normal);
            Near(new Vector3d(0, 0, 1), back.Y);
            Near(new Point3d(-0.3, EnergyMapColours.Lift, -0.5), back.Corners[0]);
        }

        [Fact]
        public void ARoomOfWalls_WhoseNormalsCancel_TakesAHorizontalPlaneAtItsBottom()
        {
            var v = new[]
            {
                new Point3d(0, 0, 1), new Point3d(4, 0, 1), new Point3d(4, 4, 1), new Point3d(0, 4, 1),
                new Point3d(0, 0, 3), new Point3d(4, 0, 3), new Point3d(4, 4, 3), new Point3d(0, 4, 3),
            };
            var walls = new[] { new[] { 0, 1, 5, 4 }, new[] { 1, 2, 6, 5 }, new[] { 2, 3, 7, 6 }, new[] { 3, 0, 4, 7 } };
            var legend = Legend(v, faces: walls);
            Near(new Vector3d(0, 0, 1), legend.Normal);
            Assert.All(legend.Corners, c => Assert.Equal(1 + EnergyMapColours.Lift, c.Z, 9));
        }

        [Fact]
        public void OnATallMap_TheGapIsStillOfTheShorterSide() =>
            Assert.Equal(6.6, Legend(Floor(6, 10)).Corners[0].X, 9);

        [Theory]
        [InlineData(0.0)]
        [InlineData(0.5)]
        public void AWallWoundHalfEachWay_HasItsLegendInItsPlane(double angle)
        {
            var (along, up) = (new Vector3d(Math.Cos(angle), Math.Sin(angle), 0), new Vector3d(0, 0, 1));
            var corner = new Point3d(7.3, -2.1, 0.4);
            var wall = new[] { corner, corner + 5 * along, corner + 5 * along + 3 * up, corner + 3 * up };
            foreach (var vertices in new[] { wall, wall.Select(p => new Point3d((float)p.X, (float)p.Y, (float)p.Z)).ToArray() })
            {
                var legend = Legend(vertices, faces: new[] { new[] { 0, 1, 2 }, new[] { 0, 3, 2 } });
                Assert.Equal(1.0, Math.Abs(legend.Normal * Vector3d.CrossProduct(along, up)), 6);
                Assert.Equal(1.0, legend.Y.Z, 6);
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void ARingOfLeaningWalls_IsReadFromAbove_WithTheBarOnTheRight(bool inward)
        {
            var v = new[]
            {
                new Point3d(-3, -3, 0), new Point3d(3, -3, 0), new Point3d(3, 3, 0), new Point3d(-3, 3, 0),
                new Point3d(-4, -4, 3), new Point3d(4, -4, 3), new Point3d(4, 4, 3), new Point3d(-4, 4, 3),
            };
            var walls = new[] { new[] { 0, 1, 5, 4 }, new[] { 1, 2, 6, 5 }, new[] { 2, 3, 7, 6 }, new[] { 3, 0, 4, 7 } };
            var legend = Legend(v, faces: inward ? walls.Select(w => Enumerable.Reverse(w).ToArray()).ToArray() : walls);
            Near(new Vector3d(0, 0, 1), legend.Normal);
            Near(new Vector3d(1, 0, 0), legend.X);
            Assert.True(legend.Corners[0].X > 4);
        }

        [Fact]
        public void TheNormal_IsWeightedByArea()
        {
            // a 10 x 10 m floor and a 1 m high upstand: the plane stays near the floor's
            var v = new[]
            {
                new Point3d(0, 0, 0), new Point3d(10, 0, 0), new Point3d(10, 10, 0), new Point3d(0, 10, 0),
                new Point3d(10, 10, 1), new Point3d(0, 10, 1),
            };
            Assert.True(Legend(v, faces: new[] { new[] { 0, 1, 2, 3 }, new[] { 3, 2, 4, 5 } }).Normal.Z > 0.99);
        }

        [Fact]
        public void AMapWithoutAnArea_HasNoLegend()
        {
            Assert.Null(EnergyMapLegend.Create(Array.Empty<Point3d>(), Array.Empty<int[]>(), Array.Empty<double>(), 0, 1, "dB(A)"));
            Assert.Null(EnergyMapLegend.Create(Floor(5, 0), OneQuad, new[] { 60.0, 70.0 }, 60, 70, "dB(A)"));
        }

        [Fact]
        public void TheBarsGradient_IsTheMapsColours()
        {
            // Rhino interpolates the corners' colours: the scale must be linear between the bar's rows
            var legend = Legend(Floor(10, 6), low: 60, high: 70);
            var rows = legend.Corners.Zip(legend.Colours).Where((_, i) => i % 2 == 0).ToArray();
            Assert.Equal(EnergyMapColours.Of(60, 60, 70), rows[0].Second);
            Assert.Equal(EnergyMapColours.Of(70, 60, 70), rows[^1].Second);
            for (var level = 60.0; level <= 70.0; level += 0.05)
            {
                var y = 1 + 4.0 * (level - 60) / 10;
                var i = Math.Min(rows.Count(r => r.First.Y <= y) - 1, rows.Length - 2);
                var t = (y - rows[i].First.Y) / (rows[i + 1].First.Y - rows[i].First.Y);
                double Mix(Func<Color, byte> c) => (1 - t) * c(rows[i].Second) + t * c(rows[i + 1].Second);
                var map = EnergyMapColours.Of(level, 60, 70);
                Assert.InRange(Mix(c => c.R) - map.R, -1.01, 1.01);
                Assert.InRange(Mix(c => c.G) - map.G, -1.01, 1.01);
                Assert.InRange(Mix(c => c.B) - map.B, -1.01, 1.01);
            }
        }

        [Fact]
        public void TheNumbers_AreTheEndsAndTheRoundStepsBetween_EachAtItsLevel()
        {
            var legend = Legend(Floor(10, 6));
            Assert.Equal(new[] { "dB(A)", "61.3", "64", "66", "68", "68.9" }, Labels(legend));
            Assert.Equal(1 + 4.0 * (64 - 61.3) / (68.9 - 61.3), legend.Texts.Single(t => t.Text == "64").At.Y, 6);
            Assert.Equal(1.0, legend.Texts.Single(t => t.Text == "61.3").At.Y, 9);
            Assert.Equal(5.0, legend.Texts.Single(t => t.Text == "68.9").At.Y, 9);
            Assert.True(legend.Texts[0].At.Y > 5.0);
        }

        [Fact]
        public void AStepTooCloseToAnEnd_IsLeftOut()
        {
            Assert.Equal(new[] { "dB(A)", "61.9", "63", "64", "65", "66", "67", "68.1" }, Labels(Legend(Floor(10, 6), new[] { 61.9, 68.1 }, 61.9, 68.1)));
            Assert.Equal(new[] { "dB(A)", "60.0", "62", "64", "66", "68", "70.0" }, Labels(Legend(Floor(10, 6), new[] { 60.0, 70.0 }, 60, 70)));
        }

        [Theory]
        [InlineData(65.06, 65.14)]
        [InlineData(61.26, 61.56)]
        [InlineData(61.255, 61.655)]
        [InlineData(-0.3, 0.1)]
        public void OnANarrowScale_TheNumbersRise(double low, double high) => AssertRising(low, high);

        [Fact]
        public void TheNumbersRise_OnAnyScale()
        {
            var random = new Random(0);
            for (var i = 0; i < 5000; i++)
            {
                var low = -20 + 120 * random.NextDouble();
                AssertRising(low, low + Math.Pow(10, -2 + 4 * random.NextDouble()));
            }
        }

        private static void AssertRising(double low, double high)
        {
            var labels = Labels(Legend(Floor(10, 6), new[] { low, high }, low, high)).Skip(1).ToArray();
            var numbers = labels.Select(l => double.Parse(l, CultureInfo.InvariantCulture)).ToArray();
            Assert.True(numbers.Zip(numbers.Skip(1)).All(n => n.First < n.Second), $"{low} to {high}: {string.Join(", ", labels)}");
        }

        [Fact]
        public void TheEnds_KeepOneDecimal_UnlessTheScaleIsNarrow()
        {
            Assert.Equal("61.0", Labels(Legend(Floor(10, 6), new[] { 61.04, 61.54 }, 61.04, 61.54))[1]);
            Assert.Equal("65.06", Labels(Legend(Floor(10, 6), new[] { 65.06, 65.14 }, 65.06, 65.14))[1]);
        }

        [Theory]
        [InlineData(40.0, 80.0, "40.0", "80.0")]
        [InlineData(35.0, 75.0, "<= 40.0", "80.0")]
        [InlineData(45.0, 85.0, "40.0", ">= 80.0")]
        [InlineData(double.NegativeInfinity, 75.0, "<= 40.0", "80.0")]
        public void AnEndThatLevelsGoPast_SaysSo(double lowest, double highest, string low, string high)
        {
            var labels = Labels(Legend(Floor(10, 6), new[] { lowest, highest }, 40, 80));
            Assert.Equal(low, labels[1]);
            Assert.Equal(high, labels[^1]);
        }

        [Fact]
        public void TheOutsideBox_IsThereOnlyWithGreyFaces_BelowTheBar()
        {
            Assert.DoesNotContain(EnergyMapColours.Outside, Legend(Floor(10, 6)).Colours);
            var legend = Legend(Floor(10, 6), new[] { 61.3, double.NaN, 68.9 });
            Assert.Equal("outside", legend.Texts[^1].Text);
            var grey = legend.Corners.Zip(legend.Colours).Where(c => c.Second == EnergyMapColours.Outside).ToArray();
            Assert.Equal(4, grey.Length);
            // a bar's width below it
            Assert.Equal(0.7, grey.Max(c => c.First.Y), 9);
            Assert.Equal(0.4, grey.Min(c => c.First.Y), 9);
        }

        [Fact]
        public void EqualLevels_AreOneBoxOfTheirColourWithOneNumber()
        {
            var legend = Legend(Floor(10, 6), new[] { 65.0, 65.0 }, 65, 65);
            Assert.Equal(new[] { "dB(A)", "65.0" }, Labels(legend));
            Assert.Single(legend.Faces);
            Assert.All(legend.Colours, c => Assert.Equal(EnergyMapColours.Of(65, 65, 65), c));
        }

        [Fact]
        public void AnEqualLevelWithPointsWithoutEnergy_SaysThatTheyGoBelowIt() =>
            Assert.Equal(new[] { "dB(A)", "<= 65.0" }, Labels(Legend(Floor(10, 6), new[] { 65.0, double.NegativeInfinity }, 65, 65)));

        [Theory]
        [InlineData(65.0)]
        [InlineData(double.NaN)]
        public void ASingleBox_IsCentredOnTheEdge_InsideTheExtent(double level)
        {
            var legend = Legend(Floor(1, 1), new[] { level }, 65, 65);
            Assert.Equal((0.35, 0.65), (Math.Round(legend.Corners.Min(c => c.Y), 9), Math.Round(legend.Corners.Max(c => c.Y), 9)));
            Assert.True(legend.Extent.Min(p => p.Y) <= 0.35 && legend.Extent.Max(p => p.Y) >= 0.65);
        }

        [Fact]
        public void WithoutAnyLevel_OnlyTheOutsideBoxIsLeft()
        {
            var legend = Legend(Floor(10, 6), new[] { double.NaN, double.NaN }, 0, 0);
            Assert.Equal(new[] { "outside" }, Labels(legend));
            Assert.Single(legend.Faces);
        }

        [Fact]
        public void AMapThatNoEnergyReaches_HasNoLegend() =>
            Assert.Null(EnergyMapLegend.Create(Floor(10, 6), OneQuad, new[] { double.NegativeInfinity }, 0, 0, "dB(A)"));

        [Theory]
        [InlineData(1.0, 0.6)]
        [InlineData(10.0, 6.0)]
        [InlineData(60.0, 40.0)]
        public void TheLegend_HasTheSameSizeOnEveryMap(double width, double depth)
        {
            var legend = Legend(Floor(width, depth));
            Assert.Equal(0.3, legend.Corners.Max(c => c.X) - legend.Corners.Min(c => c.X), 9);
            Assert.Equal(4.0, legend.Corners.Max(c => c.Y) - legend.Corners.Min(c => c.Y), 9);
            Assert.Equal(depth / 2, (legend.Corners.Max(c => c.Y) + legend.Corners.Min(c => c.Y)) / 2, 9);
            Assert.Equal(Labels(Legend(Floor(10, 6))), Labels(legend));
        }

        [Fact]
        public void TheExtent_HoldsTheBarAndTheText_SoThatRhinoDoesNotClipThem()
        {
            var legend = Legend(Floor(10, 6), new[] { 35.0, double.NaN, 85.0 }, 40, 80);
            var (right, top, bottom) = (legend.Extent.Max(p => p.X), legend.Extent.Max(p => p.Y), legend.Extent.Min(p => p.Y));
            Assert.All(legend.Corners, c => Assert.InRange(c.Y, bottom, top));
            Assert.All(legend.Texts, t => Assert.True(right >= t.At.X + 0.6 * EnergyMapLegend.TextHeight * t.Text.Length));
            Assert.True(top >= legend.Texts[0].At.Y + EnergyMapLegend.TextHeight);
        }

        [Fact]
        public void SeenFromBehind_TheTextIsTurned_AndStillRunsAwayFromTheBar()
        {
            var legend = Legend(Floor(10, 6));
            var above = legend.TextAxes(new Vector3d(0.2, -0.5, 3));
            Near(new Vector3d(1, 0, 0), above.X);
            Near(new Vector3d(0, 1, 0), above.Y);
            Assert.Equal(TextHorizontalAlignment.Left, above.Alignment);
            var below = legend.TextAxes(new Vector3d(0.2, -0.5, -3));
            Near(new Vector3d(-1, 0, 0), below.X);
            Near(new Vector3d(0, 1, 0), below.Y);
            Assert.Equal(TextHorizontalAlignment.Right, below.Alignment);
        }

        [Fact]
        public void TheTitle_IsTheAWeightedLevelOrTheBands()
        {
            Assert.Equal("dB(A)", EnergyMapLegend.Title(null));
            Assert.Equal("SPL 500 Hz [dB]", EnergyMapLegend.Title("500 Hz"));
        }

        [Fact]
        public void TheText_IsBlackOnALightBackground_AndWhiteOnADarkOne()
        {
            Assert.Equal(Color.Black, EnergyMapLegend.Ink(Color.FromArgb(157, 163, 170)));
            Assert.Equal(Color.White, EnergyMapLegend.Ink(Color.FromArgb(40, 44, 52)));
        }
    }
}
