using Microsoft.Data.Sqlite;
using Xunit;
using YoloDotnetPoc.EmbeddingStorage;

namespace YoloDotnetPoc.EmbeddingStorage.Tests;

public sealed class EmbeddingStoreTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), $"embedding-tests-{Guid.NewGuid():N}");
    private string DbPath => Path.Combine(_directory, "embeddings.db");

    public EmbeddingStoreTests() => Directory.CreateDirectory(_directory);

    private static float[] Vector(float x, float y = 0)
    {
        var values = new float[Embedding.Dimensions];
        values[0] = x;
        values[1] = y;
        return values;
    }

    [Fact]
    public void PersistAndReopenPreservesChangesOnlyWhenRequested()
    {
        var id = Guid.NewGuid();
        using (var store = new EmbeddingStore(DbPath))
        {
            store.Upsert(new Embedding(id, Vector(1, 2), "first.jpg"));
            Assert.False(File.Exists(DbPath));
            Assert.Equal("first.jpg", store.Get(id)!.FileName);
            store.Persist();
            store.Upsert(new Embedding(id, Vector(3, 4), "unpersisted.jpg"));
        }
        using (var store = new EmbeddingStore(DbPath))
        {
            Assert.Equal("first.jpg", store.Get(id)!.FileName);
            Assert.Equal(Vector(1, 2), store.Get(id)!.Vector);
            store.Upsert(new Embedding(id, Vector(5, 6), "updated.jpg"));
            Assert.Single(store.GetAll());
            store.Persist();
        }
        using (var store = new EmbeddingStore(DbPath))
        {
            Assert.Equal("updated.jpg", store.Get(id)!.FileName);
            Assert.True(store.Delete(id));
            Assert.False(store.Delete(id));
            store.Persist();
        }
        using var reopened = new EmbeddingStore(DbPath);
        Assert.Null(reopened.Get(id));
        Assert.Empty(reopened.GetAll());
    }

    [Theory]
    [InlineData(DistanceMetric.Cosine, 0, 1, 2)]
    [InlineData(DistanceMetric.Euclidean, 0, 1.41421356, 2)]
    [InlineData(DistanceMetric.Manhattan, 0, 2, 2)]
    public void SearchUsesSqliteVecAndIncludesUnpersistedData(DistanceMetric metric, double first, double second, double third)
    {
        using var store = new EmbeddingStore(DbPath);
        var a = Guid.Parse("00000000-0000-0000-0000-000000000001");
        var b = Guid.Parse("00000000-0000-0000-0000-000000000002");
        var c = Guid.Parse("00000000-0000-0000-0000-000000000003");
        store.Upsert(new Embedding(a, Vector(1, 0), "a"));
        store.Upsert(new Embedding(b, Vector(0, 1), "b"));
        store.Upsert(new Embedding(c, Vector(-1, 0), "c"));
        var results = store.Search(Vector(1, 0), metric, 3);
        Assert.Equal(new[] { a, b, c }, results.Select(x => x.Embedding.Id));
        Assert.Equal(first, results[0].Distance, 5);
        Assert.Equal(second, results[1].Distance, 5);
        Assert.Equal(third, results[2].Distance, 5);
        Assert.Equal(2, store.Search(Vector(1), metric, 2).Count);
        Assert.False(File.Exists(DbPath));
    }

    [Fact]
    public void ValidatesVectorsAndCosineZeroVectors()
    {
        using var store = new EmbeddingStore(DbPath);
        Assert.Throws<ArgumentException>(() => store.Upsert(new Embedding(Guid.NewGuid(), new float[2], "a")));
        var invalid = Vector(1);
        invalid[4] = float.NaN;
        Assert.Throws<ArgumentException>(() => store.Upsert(new Embedding(Guid.NewGuid(), invalid, "a")));
        Assert.Throws<ArgumentException>(() => store.Search(Vector(0), DistanceMetric.Cosine, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => store.Search(Vector(1), DistanceMetric.Cosine, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => store.Search(Vector(1), (DistanceMetric)100, 1));
        store.Upsert(new Embedding(Guid.NewGuid(), Vector(0), "zero"));
        Assert.Single(store.Search(Vector(1), DistanceMetric.Euclidean, 1));
        Assert.Throws<InvalidOperationException>(() => store.Search(Vector(1), DistanceMetric.Cosine, 1));
        store.Persist();
        using var reopened = new EmbeddingStore(DbPath);
        Assert.Throws<InvalidOperationException>(() => reopened.Search(Vector(1), DistanceMetric.Cosine, 1));
    }

    [Fact]
    public void MutatingReturnedVectorsDoesNotChangeStoredData()
    {
        using var store = new EmbeddingStore(DbPath);
        var id = Guid.NewGuid();
        var vector = Vector(1);
        var item = new Embedding(id, vector, "image.jpg");
        vector[0] = 9;
        store.Upsert(item);
        item.Vector[0] = 8;
        var read = store.Get(id)!;
        read.Vector[0] = 7;
        Assert.Equal(1, store.Get(id)!.Vector[0]);
        Assert.Equal(0, store.Search(Vector(1), DistanceMetric.Euclidean, 1)[0].Distance);
    }

    [Fact]
    public void InvalidOrForeignDatabasesAreNotOverwritten()
    {
        using var store = new EmbeddingStore(DbPath);
        using (var foreign = new SqliteConnection($"Data Source={DbPath};Pooling=False"))
        {
            foreign.Open();
            using var command = foreign.CreateCommand();
            command.CommandText = "CREATE TABLE unrelated (value TEXT); INSERT INTO unrelated VALUES ('keep');";
            command.ExecuteNonQuery();
        }
        Assert.Throws<InvalidDataException>(() => store.Persist());
        Assert.Throws<InvalidDataException>(() => new EmbeddingStore(DbPath));
        using var read = new SqliteConnection($"Data Source={DbPath};Mode=ReadOnly;Pooling=False");
        read.Open();
        using var query = read.CreateCommand();
        query.CommandText = "SELECT value FROM unrelated;";
        Assert.Equal("keep", query.ExecuteScalar());
    }

    [Fact]
    public void PersistFailureAndDisposedStoreAreReported()
    {
        using var store = new EmbeddingStore(Path.Combine(_directory, "missing", "db.sqlite"));
        store.Upsert(new Embedding(Guid.NewGuid(), Vector(1), "a"));
        Assert.Throws<SqliteException>(() => store.Persist());
        Assert.Single(store.GetAll());
        store.Dispose();
        Assert.Throws<ObjectDisposedException>(() => store.GetAll());
        Assert.Throws<ObjectDisposedException>(() => store.Persist());
    }

    public void Dispose() => Directory.Delete(_directory, recursive: true);
}
