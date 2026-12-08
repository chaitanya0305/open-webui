"""Vector backends must return higher-is-better scores so merged results keep the closest chunks."""

import os
import tempfile
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret')
os.environ.setdefault('DATA_DIR', tempfile.mkdtemp())

oracle23ai = pytest.importorskip('open_webui.retrieval.vector.dbs.oracle23ai')
s3vector = pytest.importorskip('open_webui.retrieval.vector.dbs.s3vector')

from open_webui.retrieval.utils import merge_and_sort_query_results  # noqa: E402

# Raw cosine distances: 0.0 is an exact match, 1.6 is nearly opposite.
NEAR, FAR = 0.0, 1.6


def _oracle_search(rows_per_query):
    client = oracle23ai.Oracle23aiClient.__new__(oracle23ai.Oracle23aiClient)
    cursor = MagicMock()
    cursor.fetchall.side_effect = rows_per_query

    @contextmanager
    def connection():
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        yield conn

    client.get_connection = connection
    return client.search('kb', vectors=[[0.1, 0.2]] * len(rows_per_query), limit=1)


def _s3_search(distances):
    client = s3vector.S3VectorClient.__new__(s3vector.S3VectorClient)
    client.bucket_name = 'bucket'
    client.client = MagicMock()
    client.client.query_vectors.return_value = {
        'vectors': [
            {'key': f'id-{i}', 'metadata': {'text': f'chunk distance={d}'}, 'distance': d}
            for i, d in enumerate(distances)
        ]
    }
    return client.search('kb', vectors=[[0.1, 0.2]], limit=len(distances))


def test_oracle_search_scores_exact_match_highest():
    rows = [[('near', 'exact match', '{}', NEAR)], [('far', 'unrelated', '{}', FAR)]]
    result = _oracle_search(rows)

    assert result.distances == [[1.0], [pytest.approx(0.2)]]
    merged = merge_and_sort_query_results(
        [
            {'distances': [d], 'documents': [doc], 'metadatas': [[{}]]}
            for d, doc in zip(result.distances, result.documents)
        ],
        k=1,
    )
    assert merged['documents'] == [['exact match']]


def test_s3vector_search_scores_exact_match_highest():
    result = _s3_search([NEAR, FAR])

    assert result.distances == [[1.0, pytest.approx(0.2)]]
    merged = merge_and_sort_query_results(
        [{'distances': result.distances, 'documents': result.documents, 'metadatas': result.metadatas}], k=1
    )
    assert merged['documents'] == [['chunk distance=0.0']]
