using Xunit;
using YoloDotnetPoc.Inference;

namespace YoloDotnetPoc.Inference.Tests;

public class InferenceTests
{
    private static string RequiredPath(string variable) =>
        Environment.GetEnvironmentVariable(variable)
        ?? throw new InvalidOperationException($"Set {variable} to run integration tests.");

    [Fact]
    public void DetectionReturnsPixelBoxesAndIndependentResults()
    {
        using var detector = new ObjectDetector(RequiredPath("YOLO_TEST_DETECTION_MODEL"));
        var image = RequiredPath("YOLO_TEST_IMAGE");
        var first = detector.Detect(image);
        Assert.Contains(first, x => x.Label == "bus" && x.Confidence > 0.5 && x.Box.Right > x.Box.Left && x.Box.Bottom > x.Box.Top);
        Assert.Contains(first, x => x.Label == "person");
        var count = first.Count;
        detector.Detect(image, confidence: 1);
        Assert.Equal(count, first.Count);
        Assert.Empty(detector.Detect(image, confidence: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Detect(image, confidence: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Detect(image, iou: 1.1));
    }

    [Fact]
    public void PoseReturnsOrderedKeypoints()
    {
        using var estimator = new PoseEstimator(RequiredPath("YOLO_TEST_POSE_MODEL"));
        var poses = estimator.Estimate(RequiredPath("YOLO_TEST_IMAGE"));
        Assert.NotEmpty(poses);
        Assert.All(poses, pose =>
        {
            Assert.Equal("person", pose.Label);
            Assert.Equal(17, pose.KeyPoints.Count);
            Assert.All(pose.KeyPoints, point => Assert.InRange(point.Confidence!.Value, 0, 1));
        });
        Assert.InRange(poses[0].KeyPoints[0].X, 100, 200);
        Assert.InRange(poses[0].KeyPoints[0].Y, 400, 480);
    }

    [Fact]
    public void PoseStreamMatchesPathAndLeavesCallerStreamOpen()
    {
        using var estimator = new PoseEstimator(RequiredPath("YOLO_TEST_POSE_MODEL"));
        var path = RequiredPath("YOLO_TEST_IMAGE");
        var expected = estimator.Estimate(path);
        using var stream = File.OpenRead(path);
        var actual = estimator.Estimate(stream);
        Assert.True(stream.CanRead);
        Assert.Equal(expected.Count, actual.Count);
        for (var i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].Box, actual[i].Box);
            Assert.Equal(expected[i].Confidence, actual[i].Confidence);
            Assert.Equal(expected[i].KeyPoints, actual[i].KeyPoints);
        }
        using var invalid = new MemoryStream([1, 2, 3]);
        Assert.Throws<InvalidDataException>(() => estimator.Estimate(invalid));
        Assert.True(invalid.CanRead);
        using var prefixed = new MemoryStream();
        prefixed.Write(new byte[13]);
        prefixed.Write(File.ReadAllBytes(path));
        prefixed.Position = 13;
        var fromCurrentPosition = estimator.Estimate(prefixed);
        Assert.Equal(expected.Count, fromCurrentPosition.Count);
        Assert.Equal(expected[0].Box, fromCurrentPosition[0].Box);
        Assert.True(prefixed.CanRead);
    }

    [Fact]
    public void ClassificationReturnsRankedTopFive()
    {
        using var classifier = new ImageClassifier(RequiredPath("YOLO_TEST_CLASSIFICATION_MODEL"));
        var results = classifier.Classify(RequiredPath("YOLO_TEST_IMAGE"));
        Assert.Equal(5, results.Count);
        Assert.Equal("minibus", results[0].Label);
        Assert.All(results, result => Assert.InRange(result.Confidence, 0, 1));
        Assert.Equal(results.OrderByDescending(x => x.Confidence), results);
    }

    [Fact]
    public void ModelAndImageErrorsAreExplicit()
    {
        Assert.Throws<FileNotFoundException>(() => new ObjectDetector("missing-model.onnx"));
        Assert.Throws<ArgumentException>(() => new ObjectDetector(RequiredPath("YOLO_TEST_CLASSIFICATION_MODEL")));
        Assert.Throws<NotSupportedException>(() => new ObjectDetector(RequiredPath("YOLO_TEST_RAW_DETECTION_MODEL")));
        using var classifier = new ImageClassifier(RequiredPath("YOLO_TEST_CLASSIFICATION_MODEL"));
        Assert.Throws<FileNotFoundException>(() => classifier.Classify("missing-image.jpg"));
        var invalidImage = Path.GetTempFileName();
        try
        {
            File.WriteAllText(invalidImage, "not an image");
            Assert.Throws<InvalidDataException>(() => classifier.Classify(invalidImage));
        }
        finally
        {
            File.Delete(invalidImage);
        }
        classifier.Dispose();
        Assert.Throws<ObjectDisposedException>(() => classifier.Classify(RequiredPath("YOLO_TEST_IMAGE")));
    }
}
