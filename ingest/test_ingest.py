import unittest
from ingest import chunk_text, normalize_list_field

class TestChunker(unittest.TestCase):
    def test_chunk_size_bounds(self):
        # Create a long text that should be split
        text = "This is sentence one. " * 100
        chunks = chunk_text(text, target_size=500, overlap=100, max_size=1200)
        
        for chunk in chunks:
            # Check that no chunk exceeds max size
            self.assertLessEqual(len(chunk), 1200)
            
            # Check that chunks are reasonably sized (allowing some variance)
            if chunk != chunks[-1]:  # Skip last chunk which might be shorter
                self.assertGreater(len(chunk), 300)  # At least 60% of target
    
    def test_chunk_overlap(self):
        # Create text with distinct sentences
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunks = chunk_text(text, target_size=30, overlap=15)
        
        # Check that consecutive chunks have overlap
        for i in range(len(chunks) - 1):
            chunk1 = chunks[i]
            chunk2 = chunks[i + 1]
            
            # Find overlap between chunks
            overlap_found = False
            for j in range(len(chunk1)):
                if chunk2.startswith(chunk1[j:]):
                    overlap_found = True
                    break
            
            self.assertTrue(overlap_found, f"No overlap found between chunks {i} and {i+1}")
    
    def test_short_text(self):
        # Test that short text returns single chunk
        text = "This is a short text."
        chunks = chunk_text(text)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)
    
    def test_normalize_list_field(self):
        # Test comma separation
        self.assertEqual(
            normalize_list_field("A, B, C"),
            ["A", "B", "C"]
        )
        
        # Test semicolon separation
        self.assertEqual(
            normalize_list_field("X; Y; Z"),
            ["X", "Y", "Z"]
        )
        
        # Test mixed separators
        self.assertEqual(
            normalize_list_field("A, B; C"),
            ["A", "B", "C"]
        )
        
        # Test empty/whitespace items
        self.assertEqual(
            normalize_list_field("A,, B, , C"),
            ["A", "B", "C"]
        )
        
        # Test NaN handling
        import math
        self.assertEqual(normalize_list_field(float('nan')), [])

if __name__ == '__main__':
    unittest.main() 