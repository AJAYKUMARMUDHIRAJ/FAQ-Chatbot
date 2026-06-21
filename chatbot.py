import nltk
import string
from collections import Counter
from math import sqrt

nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

STOPWORDS = set(nltk.corpus.stopwords.words('english'))
LEMMATIZER = nltk.WordNetLemmatizer()

faqs = [
    ("Hi", "Hello! How can I assist you?"),
    ("What is your name?", "I am an FAQ chatbot."),
    ("What courses do you offer?", "We offer Python, Java, Web Development, Data Science, and Machine Learning courses."),
    ("What are your working hours?", "Our working hours are 9 AM to 6 PM, Monday to Friday."),
    ("How can I contact support?", "You can contact support at support@example.com or call +91-9876543210."),
    ("Where are you located?", "We are located in Hyderabad at 123 Tech Park, HITECH City."),
    ("Do you offer online classes?", "Yes, we offer both online and classroom training with flexible schedules."),
    ("How can I enroll?", "Visit our website or email admissions@example.com to enroll. Registration takes 5 minutes."),
    ("What is the course duration?", "Course duration varies: Python (6 weeks), Java (8 weeks), Web Dev (10 weeks), Data Science (12 weeks)."),
    ("What are the prerequisites?", "Basic knowledge of programming is required. We offer a free bootcamp for beginners."),
    ("Do you offer certificates?", "Yes, we provide industry-recognized certificates upon course completion."),
    ("What is the fee structure?", "Fees range from Rs. 5,000 to Rs. 25,000 depending on the course. EMI options available."),
    ("Can I reschedule my class?", "Yes, you can reschedule up to 2 classes per month. Submit requests via your student portal."),
    ("What is the refund policy?", "Full refund if you withdraw within 7 days of enrollment. 50% refund after that."),
    ("Do you offer job placement assistance?", "Yes, we have 100% placement assistance with our partner companies."),
    ("What are the payment options?", "We accept credit card, debit card, UPI, bank transfer, and EMI through our partner banks."),
    ("How long after course completion will I get a job?", "Our students get placed within 2-3 months on average. 95% placement rate."),
    ("Is there a discount available?", "Yes, we offer 20% early bird discount for enrollments in the first week of the month."),
    ("Can I get a trial class?", "Absolutely! Book a free trial class on our website. No credit card required."),
    ("What is your instructor qualification?", "All instructors have 5+ years of industry experience and are certified professionals."),
]


def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    cleaned = []
    for token in tokens:
        if token in string.punctuation:
            continue
        if token.isdigit():
            continue
        if token in STOPWORDS:
            continue
        cleaned.append(LEMMATIZER.lemmatize(token))
    return cleaned


def vectorize(tokens, vocabulary):
    frequencies = Counter(tokens)
    return [frequencies[word] for word in vocabulary]


def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm1 = sqrt(sum(a * a for a in v1))
    norm2 = sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def find_best_answer(query, threshold=0.25):
    query = query.strip()
    if not query:
        return None, 0.0

    query_tokens = preprocess(query)
    if not query_tokens:
        return None, 0.0

    for question, answer in faqs:
        if question.lower() == query.lower():
            return answer, 1.0

    vocabulary = sorted(set(query_tokens) | {word for question, _ in faqs for word in preprocess(question)})
    query_vector = vectorize(query_tokens, vocabulary)

    best_score = 0.0
    best_answer = None
    for question, answer in faqs:
        question_tokens = preprocess(question)
        question_vector = vectorize(question_tokens, vocabulary)
        score = cosine_similarity(query_vector, question_vector)
        if score > best_score:
            best_score = score
            best_answer = answer

    if best_score < threshold:
        return None, best_score
    return best_answer, best_score


def display_help():
    print("\n" + "="*60)
    print("Available Topics:")
    print("="*60)
    for idx, (question, _) in enumerate(faqs, 1):
        print(f"{idx}. {question}")
    print("="*60)
    print("Type 'help' to see this list, 'exit' to quit.\n")


def run_chatbot():
    print("\n" + "="*60)
    print("Welcome to FAQ Chatbot")
    print("="*60)
    print("FAQ chatbot ready. Type a question or 'exit' to quit.")
    print("Type 'help' to see all available topics.\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in {"exit", "quit"}:
            print("\nBot: Thank you for using our chatbot. Goodbye!")
            break
        
        if user_input.lower() == "help":
            display_help()
            continue

        if not user_input:
            print("Bot: Please type a question or 'help' for available topics.\n")
            continue

        answer, score = find_best_answer(user_input)
        if answer:
            print(f"Bot: {answer}")
            print(f"[Confidence: {score:.0%}]\n")
        else:
            print("Bot: Sorry, that is not my domain. Please try a different question.")
            print("Type 'help' to see available topics.\n")


if __name__ == "__main__":
    run_chatbot()