using System.Buffers.Binary;
using Microsoft.Data.Sqlite;

namespace YoloDotnetPoc.EmbeddingStorage;

public sealed class EmbeddingStore : IDisposable
{
    private const int ApplicationId = 0x594F4C4F;
    private readonly string _path;
    private readonly SqliteConnection _memory;
    private bool _disposed;

    public EmbeddingStore(string dbPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(dbPath);
        _path = Path.GetFullPath(dbPath);
        _memory = OpenConnection(":memory:", SqliteOpenMode.Memory);
        try
        {
            _memory.LoadVector();
            if (File.Exists(_path))
            {
                using var source = OpenConnection(_path, SqliteOpenMode.ReadOnly);
                ValidateDatabase(source);
                source.BackupDatabase(_memory);
            }
            else
            {
                using var command = _memory.CreateCommand();
                command.CommandText = """
                    PRAGMA application_id = 1498369103;
                    PRAGMA user_version = 1;
                    CREATE TABLE embeddings (
                        id TEXT PRIMARY KEY NOT NULL,
                        filename TEXT NOT NULL,
                        vector BLOB NOT NULL CHECK(typeof(vector) = 'blob' AND length(vector) = 2048),
                        is_zero INTEGER NOT NULL CHECK(is_zero IN (0, 1))
                    ) STRICT;
                    CREATE INDEX embeddings_is_zero ON embeddings(is_zero);
                    """;
                command.ExecuteNonQuery();
            }
        }
        catch
        {
            _memory.Dispose();
            throw;
        }
    }

    public void Upsert(Embedding embedding)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(embedding);
        var (blob, isZero) = Encode(embedding.Vector);
        using var command = _memory.CreateCommand();
        command.CommandText = """
            INSERT INTO embeddings(id, filename, vector, is_zero)
            VALUES ($id, $filename, $vector, $zero)
            ON CONFLICT(id) DO UPDATE SET filename=excluded.filename, vector=excluded.vector, is_zero=excluded.is_zero;
            """;
        command.Parameters.AddWithValue("$id", embedding.Id.ToString("D"));
        command.Parameters.AddWithValue("$filename", embedding.FileName);
        command.Parameters.AddWithValue("$vector", blob);
        command.Parameters.AddWithValue("$zero", isZero ? 1 : 0);
        command.ExecuteNonQuery();
    }

    public Embedding? Get(Guid id)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var command = _memory.CreateCommand();
        command.CommandText = "SELECT id, filename, vector FROM embeddings WHERE id = $id;";
        command.Parameters.AddWithValue("$id", id.ToString("D"));
        using var reader = command.ExecuteReader();
        return reader.Read() ? ReadEmbedding(reader) : null;
    }

    public IReadOnlyList<Embedding> GetAll()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var command = _memory.CreateCommand();
        command.CommandText = "SELECT id, filename, vector FROM embeddings ORDER BY id;";
        using var reader = command.ExecuteReader();
        var results = new List<Embedding>();
        while (reader.Read()) results.Add(ReadEmbedding(reader));
        return results;
    }

    public bool Delete(Guid id)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var command = _memory.CreateCommand();
        command.CommandText = "DELETE FROM embeddings WHERE id = $id;";
        command.Parameters.AddWithValue("$id", id.ToString("D"));
        return command.ExecuteNonQuery() != 0;
    }

    public IReadOnlyList<SearchResult> Search(float[] vector, DistanceMetric metric, int limit)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (blob, isZero) = Encode(vector);
        if (limit <= 0) throw new ArgumentOutOfRangeException(nameof(limit));
        var function = metric switch
        {
            DistanceMetric.Cosine => "vec_distance_cosine",
            DistanceMetric.Euclidean => "vec_distance_L2",
            DistanceMetric.Manhattan => "vec_distance_L1",
            _ => throw new ArgumentOutOfRangeException(nameof(metric))
        };
        if (metric == DistanceMetric.Cosine)
        {
            if (isZero) throw new ArgumentException("Cosine distance is undefined for the zero vector.", nameof(vector));
            using var zeroCheck = _memory.CreateCommand();
            zeroCheck.CommandText = "SELECT EXISTS(SELECT 1 FROM embeddings WHERE is_zero = 1);";
            if (Convert.ToInt64(zeroCheck.ExecuteScalar()) != 0)
                throw new InvalidOperationException("Cosine distance is undefined because the store contains a zero vector.");
        }

        using var command = _memory.CreateCommand();
        command.CommandText = $"""
            SELECT id, filename, vector, {function}(vector, $vector) AS distance
            FROM embeddings ORDER BY distance, id LIMIT $limit;
            """;
        command.Parameters.AddWithValue("$vector", blob);
        command.Parameters.AddWithValue("$limit", limit);
        using var reader = command.ExecuteReader();
        var results = new List<SearchResult>();
        while (reader.Read())
        {
            if (reader.IsDBNull(3) || !double.IsFinite(reader.GetDouble(3)))
                throw new InvalidOperationException("sqlite-vec returned a non-finite distance. Check vector magnitudes.");
            results.Add(new SearchResult(ReadEmbedding(reader), reader.GetDouble(3)));
        }
        return results;
    }

    public void Persist()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var exists = File.Exists(_path);
        using var destination = OpenConnection(_path, exists ? SqliteOpenMode.ReadWrite : SqliteOpenMode.ReadWriteCreate);
        if (exists) ValidateDatabase(destination);
        _memory.BackupDatabase(destination);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _memory.Dispose();
    }

    private static SqliteConnection OpenConnection(string path, SqliteOpenMode mode)
    {
        var connection = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = path,
            Mode = mode,
            Pooling = false
        }.ToString());
        try
        {
            connection.Open();
            return connection;
        }

        catch
        {
            connection.Dispose();
            throw;
        }
    }

    private static void ValidateDatabase(SqliteConnection connection)
    {
        using var command = connection.CreateCommand();
        command.CommandText = "PRAGMA application_id;";
        if (Convert.ToInt64(command.ExecuteScalar()) != ApplicationId)
            throw new InvalidDataException("The file is not an embedding store database.");
        command.CommandText = "PRAGMA user_version;";
        if (Convert.ToInt64(command.ExecuteScalar()) != 1)
            throw new InvalidDataException("Unsupported embedding store database version.");
    }

    private static (byte[] Blob, bool IsZero) Encode(float[] vector)
    {
        ArgumentNullException.ThrowIfNull(vector);
        if (vector.Length != Embedding.Dimensions)
            throw new ArgumentException($"A vector must contain exactly {Embedding.Dimensions} elements.", nameof(vector));
        var blob = new byte[Embedding.Dimensions * sizeof(float)];
        var isZero = true;
        for (var i = 0; i < vector.Length; i++)
        {
            if (!float.IsFinite(vector[i]))
                throw new ArgumentException("Vector values must be finite.", nameof(vector));
            isZero &= vector[i] == 0;
            BinaryPrimitives.WriteSingleLittleEndian(blob.AsSpan(i * sizeof(float)), vector[i]);
        }
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("sqlite-vec requires native little-endian float32 vectors.");
        return (blob, isZero);
    }

    private static Embedding ReadEmbedding(SqliteDataReader reader)
    {
        var bytes = (byte[])reader.GetValue(2);
        if (bytes.Length != Embedding.Dimensions * sizeof(float))
            throw new InvalidDataException("Stored embedding has an invalid length.");
        var vector = new float[Embedding.Dimensions];
        for (var i = 0; i < vector.Length; i++)
            vector[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * sizeof(float)));
        return new Embedding(Guid.Parse(reader.GetString(0)), vector, reader.GetString(1));
    }
}
