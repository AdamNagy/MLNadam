using Xunit;
using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction.Tests;

public class ClothingRegionCalculatorTests
{
    private readonly ClothingRegionCalculator _calculator = new(PoseKeyPointLayout.Coco17);

    [Fact]
    public void StandingPoseProducesOverlappingBodyRegionsAndSeparateAnatomicalShoes()
    {
        var pose = TestImages.StandingPose();
        var regions = _calculator.Calculate(pose, 200, 300);
        Assert.All(regions, region =>
        {
            Assert.Equal(ClothingRegionStatus.Produced, region.Status);
            Assert.True(region.IsEstimated);
            Assert.False(region.IsClipped);
            if (region.Type is ClothingRegionType.UpperBody or ClothingRegionType.LowerBody)
                Assert.All(region.UsedKeyPointIndices, i => AssertContains(region.Box!, pose.KeyPoints[i]));
            Assert.Equal(region.UsedKeyPointIndices.Min(i => pose.KeyPoints[i].Confidence!.Value),
                region.MinimumKeyPointConfidence);
        });
        var upper = regions.Single(r => r.Type == ClothingRegionType.UpperBody);
        var lower = regions.Single(r => r.Type == ClothingRegionType.LowerBody);
        Assert.True(upper.Box!.Bottom > lower.Box!.Top);
        Assert.True(upper.Box.Top > pose.Box.Top);
        var left = regions.Single(r => r.Type == ClothingRegionType.LeftShoe);
        var right = regions.Single(r => r.Type == ClothingRegionType.RightShoe);
        AssertContains(left.Box!, pose.KeyPoints[15]);
        AssertContains(right.Box!, pose.KeyPoints[16]);
        Assert.True(left.Box!.Left < right.Box!.Left);

        var mirrored = pose with
        {
            KeyPoints = pose.KeyPoints.Select(p => p with { X = 200 - p.X }).ToArray()
        };
        var mirroredRegions = _calculator.Calculate(mirrored, 200, 300);
        Assert.True(mirroredRegions.Single(r => r.Type == ClothingRegionType.LeftShoe).Box!.Left
            > mirroredRegions.Single(r => r.Type == ClothingRegionType.RightShoe).Box!.Left);
    }

    [Fact]
    public void MissingAnkleDoesNotFabricateFullLowerBodyOrItsShoe()
    {
        var pose = TestImages.WithPoint(TestImages.StandingPose(), 15, new KeyPoint(85, 240, null));
        var regions = _calculator.Calculate(pose, 200, 300);
        Assert.Equal(ClothingRegionStatus.Produced, regions[0].Status);
        Assert.Equal(ClothingRegionStatus.InsufficientKeypoints, regions[1].Status);
        Assert.Equal(ClothingRegionStatus.InsufficientKeypoints, regions[2].Status);
        Assert.Null(regions[2].Box);
        Assert.DoesNotContain(15, regions[2].UsedKeyPointIndices);
        Assert.Equal(ClothingRegionStatus.Produced, regions[3].Status);
    }

    [Fact]
    public void LowConfidenceOptionalElbowCannotExpandUpperCrop()
    {
        var pose = TestImages.WithPoint(TestImages.StandingPose(), 7, new KeyPoint(-10000, -10000, 0.1));
        var upper = _calculator.Calculate(pose, 200, 300)[0];
        Assert.Equal(ClothingRegionStatus.Produced, upper.Status);
        Assert.DoesNotContain(7, upper.UsedKeyPointIndices);
        Assert.False(upper.IsClipped);
    }

    [Fact]
    public void RotatedAndSeatedPosesUseJointGeometryInsteadOfImageThirds()
    {
        var standing = TestImages.StandingPose();
        var rotated = standing with
        {
            KeyPoints = standing.KeyPoints.Select(p => p with { X = 300 - p.Y, Y = p.X }).ToArray()
        };
        var seated = TestImages.WithPoint(standing, 13, new KeyPoint(45, 125, 0.9));
        seated = TestImages.WithPoint(seated, 15, new KeyPoint(45, 220, 0.9));
        foreach (var (pose, width, height) in new[] { (rotated, 300, 200), (seated, 200, 300) })
        {
            var regions = _calculator.Calculate(pose, width, height);
            Assert.All(regions, region => Assert.Equal(ClothingRegionStatus.Produced, region.Status));
            AssertContains(regions[1].Box!, pose.KeyPoints[13]);
            AssertContains(regions[1].Box!, pose.KeyPoints[15]);
            AssertContains(regions[2].Box!, pose.KeyPoints[15]);
        }
    }

    [Fact]
    public void RegionsAreClippedBeforeMinimumSizeIsChecked()
    {
        var pose = TestImages.WithPoint(TestImages.StandingPose(), 15, new KeyPoint(85, 295, 0.9));
        var shoe = _calculator.Calculate(pose, 200, 300)[2];
        Assert.True(shoe.IsClipped);
        Assert.Equal(300, shoe.Box!.Bottom);
        Assert.Equal(ClothingRegionStatus.Produced, shoe.Status);

        pose = TestImages.WithPoint(pose, 15, new KeyPoint(85, 1000, 0.9));
        shoe = _calculator.Calculate(pose, 200, 300)[2];
        Assert.Equal(ClothingRegionStatus.TooSmall, shoe.Status);
        Assert.Null(shoe.Box);
        Assert.True(shoe.IsClipped);
    }

    [Fact]
    public void DegenerateOrTinyGeometryIsRejectedEvenWithHighConfidence()
    {
        var pose = TestImages.StandingPose();
        pose = TestImages.WithPoint(pose, 15, pose.KeyPoints[13]);
        Assert.Equal(ClothingRegionStatus.TooSmall, _calculator.Calculate(pose, 200, 300)[2].Status);
        var calculator = new ClothingRegionCalculator(PoseKeyPointLayout.Coco17,
            new() { MinimumCropSize = 100 });
        Assert.Equal(ClothingRegionStatus.TooSmall, calculator.Calculate(TestImages.StandingPose(), 200, 300)[3].Status);
    }

    [Fact]
    public void MinimumCropSizeIsInclusive()
    {
        var pose = TestImages.StandingPose();
        var box = _calculator.Calculate(pose, 200, 300)[2].Box!;
        var size = Math.Min(box.Right - box.Left, box.Bottom - box.Top);
        var exact = new ClothingRegionCalculator(PoseKeyPointLayout.Coco17,
            new() { MinimumCropSize = size });
        var larger = new ClothingRegionCalculator(PoseKeyPointLayout.Coco17,
            new() { MinimumCropSize = size + 1 });
        Assert.Equal(ClothingRegionStatus.Produced, exact.Calculate(pose, 200, 300)[2].Status);
        Assert.Equal(ClothingRegionStatus.TooSmall, larger.Calculate(pose, 200, 300)[2].Status);
    }

    [Fact]
    public void InvalidModelResultsAndConfigurationFailExplicitly()
    {
        var pose = TestImages.StandingPose();
        Assert.Throws<NotSupportedException>(() => _calculator.Calculate(
            pose with { KeyPoints = pose.KeyPoints.Take(16).ToArray() }, 200, 300));
        Assert.Throws<NotSupportedException>(() => _calculator.Calculate(pose with { Label = "dog" }, 200, 300));
        Assert.Throws<NotSupportedException>(() => new ClothingRegionCalculator((PoseKeyPointLayout)123));
        Assert.Throws<InvalidDataException>(() => _calculator.Calculate(
            TestImages.WithPoint(pose, 5, new KeyPoint(80, 40, double.NaN)), 200, 300));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ClothingRegionCalculator(
            PoseKeyPointLayout.Coco17, new() { KeyPointConfidence = double.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ClothingRegionCalculator(
            PoseKeyPointLayout.Coco17, new() { MinimumCropSize = 0 }));
    }

    private static void AssertContains(BoundingBox box, KeyPoint point)
    {
        Assert.InRange(point.X, box.Left, box.Right - 1);
        Assert.InRange(point.Y, box.Top, box.Bottom - 1);
    }
}
