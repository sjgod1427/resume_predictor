import re
from spellchecker import SpellChecker
from textblob import TextBlob
import pdfplumber
from docx import Document
import io


def clean_resume(text: str) -> str:
    """Clean resume text by removing URLs, hashtags, mentions, special characters."""
    clean_text = re.sub(r'http\S+\s?', ' ', text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+\s?', ' ', clean_text)
    clean_text = re.sub(r'@\S+', ' ', clean_text)
    clean_text = re.sub(r'[%s]' % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text)
    return clean_text.strip()


def correct_spelling(text: str) -> dict:
    """Perform spell checking and return corrections."""
    spell = SpellChecker()

    # Technical terms whitelist - don't flag these as misspellings
    tech_terms = {
        'python', 'pytorch', 'tensorflow', 'sklearn', 'scikit', 'numpy', 'pandas',
        'nlp', 'api', 'apis', 'sql', 'nosql', 'mysql', 'postgresql', 'mongodb',
        'javascript', 'typescript', 'nodejs', 'reactjs', 'vuejs', 'angularjs',
        'html', 'css', 'scss', 'sass', 'json', 'xml', 'yaml', 'yml',
        'aws', 'gcp', 'azure', 'docker', 'kubernetes', 'devops', 'cicd',
        'github', 'gitlab', 'bitbucket', 'jira', 'agile', 'scrum',
        'java', 'kotlin', 'swift', 'golang', 'rust', 'cpp', 'csharp',
        'ml', 'ai', 'dl', 'cnn', 'rnn', 'lstm', 'bert', 'gpt', 'llm',
        'etl', 'hadoop', 'spark', 'kafka', 'redis', 'elasticsearch',
        'sap', 'erp', 'crm', 'saas', 'paas', 'iaas',
        'restful', 'graphql', 'microservices', 'frontend', 'backend',
        'fullstack', 'linux', 'unix', 'macos', 'ios', 'android',
        'opencv', 'keras', 'fastapi', 'django', 'flask', 'springboot',
        'blockchain', 'ethereum', 'solidity', 'nft', 'defi',
        'cybersecurity', 'infosec', 'vpn', 'ssl', 'tls', 'oauth',
        'ux', 'ui', 'figma', 'photoshop', 'illustrator',
        'pmo', 'kpi', 'roi', 'sla', 'poc', 'mvp',
    }

    # Extract words (only alphabetic, length > 2)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())

    # Find misspelled words, excluding tech terms
    misspelled = spell.unknown(words) - tech_terms

    corrections = {}
    for word in misspelled:
        correction = spell.correction(word)
        if correction and correction != word:
            corrections[word] = correction

    return corrections


def apply_spell_corrections(text: str, corrections: dict) -> str:
    """Apply spell corrections to text."""
    corrected_text = text
    for wrong, right in corrections.items():
        # Case-insensitive replacement
        pattern = re.compile(re.escape(wrong), re.IGNORECASE)
        corrected_text = pattern.sub(right, corrected_text)
    return corrected_text


def get_text_statistics(text: str) -> dict:
    """Get basic text statistics."""
    words = text.split()
    sentences = re.split(r'[.!?]+', text)

    return {
        "word_count": len(words),
        "character_count": len(text),
        "sentence_count": len([s for s in sentences if s.strip()]),
        "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0
    }


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF file."""
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from uploaded file based on extension."""
    filename_lower = filename.lower()

    if filename_lower.endswith('.pdf'):
        return extract_text_from_pdf(file_bytes)
    elif filename_lower.endswith('.docx'):
        return extract_text_from_docx(file_bytes)
    elif filename_lower.endswith('.txt'):
        return file_bytes.decode('utf-8', errors='ignore')
    else:
        # Try to decode as text
        return file_bytes.decode('utf-8', errors='ignore')
