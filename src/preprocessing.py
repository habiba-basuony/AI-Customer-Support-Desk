import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data silently
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Add domain-specific stop words to reduce noise
custom_stop_words = {'productpurchased', 'im', 'issue', 'please', 'assist', 'thanks', 'thank'}
stop_words = stop_words.union(custom_stop_words)

def clean_text(text):
    # 1. Lowercase
    text = str(text).lower()

    # 2. Remove noise (URLs, HTML tags, special characters, and numbers)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)

    # 3. Tokenize
    words = nltk.word_tokenize(text)

    # 4. Remove stop words & 5. Lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return ' '.join(words)