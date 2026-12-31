import json
import shutil
import tempfile
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from . import rag
from .models import Record


class RagPipelineTests(TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.temp_media = tempfile.mkdtemp()
        self.user_a = User.objects.create_user(username='alice', password='password123')
        self.user_b = User.objects.create_user(username='bob', password='password123')
        rag._chroma_collection = None

    def tearDown(self):
        rag._chroma_collection = None
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_chunk_text_creates_overlapping_chunks(self):
        sample = 'Patient diagnosed with mild hypertension. ' * 25
        chunks = rag.chunk_text(sample, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 205)

    def test_ai_chat_requires_login(self):
        resp = self.client.post(
            reverse('ai_chat'),
            data=json.dumps({'message': 'What medication was prescribed?'}),
            content_type='application/json',
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn('/core/login/', resp.url)

    def test_per_user_rag_isolation_and_deletion(self):
        with override_settings(
            CHROMA_DB_DIR=self.temp_dir,
            MEDIA_ROOT=self.temp_media,
            GEMINI_API_KEY='',
        ):
            rag._chroma_collection = None

            file_a = SimpleUploadedFile(
                'alice_report.txt',
                b'Patient Alice was prescribed Metformin 500mg twice daily for blood sugar control.',
                content_type='text/plain',
            )
            record_a = Record.objects.create(user=self.user_a, title='Alice Lab Report', file=file_a)
            res_a = rag.index_record(record_a)
            self.assertEqual(res_a['status'], 'indexed')
            self.assertGreaterEqual(res_a['chunks_indexed'], 1)

            # User A can retrieve Alice's record
            chunks_a = rag.retrieve_relevant_chunks(self.user_a.id, 'Metformin dosage')
            self.assertEqual(len(chunks_a), 1)
            self.assertEqual(chunks_a[0]['title'], 'Alice Lab Report')

            # User B must NOT retrieve Alice's record (strict metadata filtering)
            chunks_b = rag.retrieve_relevant_chunks(self.user_b.id, 'Metformin dosage')
            self.assertEqual(chunks_b, [])

            # Authenticated AI chat returns grounded preview & sources
            self.client.login(username='alice', password='password123')
            resp = self.client.post(
                reverse('ai_chat'),
                data=json.dumps({'message': 'What medication was prescribed?'}),
                content_type='application/json',
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertIn('Alice Lab Report', payload['sources'])
            self.assertIn('Metformin', payload['reply'])

            # Deleting record removes chunks from ChromaDB
            rag.delete_record_chunks(record_a.id)
            chunks_after_delete = rag.retrieve_relevant_chunks(self.user_a.id, 'Metformin dosage')
            self.assertEqual(chunks_after_delete, [])

    @patch('core.rag.call_gemini_rag', return_value='Per Alice Lab Report, Metformin 500mg was prescribed.')
    def test_gemini_rag_mode_with_api_key(self, mock_gemini):
        with override_settings(
            CHROMA_DB_DIR=self.temp_dir,
            MEDIA_ROOT=self.temp_media,
            GEMINI_API_KEY='test-key',
        ):
            rag._chroma_collection = None
            file_a = SimpleUploadedFile(
                'alice_report.txt',
                b'Patient Alice was prescribed Metformin 500mg twice daily.',
                content_type='text/plain',
            )
            record_a = Record.objects.create(user=self.user_a, title='Alice Lab Report', file=file_a)
            rag.index_record(record_a)

            result = rag.answer_user_question(self.user_a.id, 'What medication was prescribed?')
            self.assertEqual(result['mode'], 'gemini_rag')
            self.assertEqual(result['sources'], ['Alice Lab Report'])
            mock_gemini.assert_called_once()
