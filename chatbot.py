from faq_data import faq_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("FAQ Chatbot is ready!")
print("Number of FAQs:", len(faq_data))

# Building the actual intelligence of our chatbot.
# Get all questions from our FAQ Database
questions = list(faq_data.keys())
# Create the TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words="english")
# Convert FAQ questions into numerical values
faq_vectors = vectorizer.fit_transform(questions)
# Function to find the best matching answer:
def get_answer(user_question):
    # Convert user's question into numerical values
    user_vector = vectorizer.transform([user_question])
    # Check if the question contains recognizable words
    if user_vector.nnz == 0:
        return "Sorry, I don't have an answer to that question." 
    # Calculate similarity between questions
    similarities = cosine_similarity(user_vector, faq_vectors)
    # Find the question with the highest similarity
    best_match_index = similarities.argmax()
    # Get the similarities score
    best_score = similarities[0][best_match_index]
    # Reject question with low similarity
    if best_score < 0.25:
        return "Sorry, i don't have an answer to that question."
    # Return the matching answer
    return faq_data[questions[best_match_index]]
# Start the Chatbot
print("\n============================================================================================================================")
print("                                        WELCOME TO AI CHATBOT")
print("==============================================================================================================================")
print("\nYou can ask me questions.")
print("Type 'exit' to stop the chatbot.")

# Continuous conversation
while True:
    # Get question from user
    user_question = input("\nYou: ")
    # Convert input to lowercase & remove extra spaces:
    message = user_question.lower().strip()
    # Check if user wants to exit
    if user_question.lower() == "exit":
        print("\nChatbot: Goodbye! Thanks for chatting.")
        break
    elif message in ["hi", "hello", "hey"]:
        print("\nChatbot: Hello! Welcome. How can I help you today?")
    elif message in ["thank you", "thanks"]:
        print("\nChatbot: You're welcome! Happy to help.")
    elif message in ["good morning", "good afternoon", "good evening"]:
        print("\nChatbot: You're welcome!. How can I help you today?")
    else:
        # Get chatbot response
        response = get_answer(user_question)
        # Display response
        print("\nChatbot:", response)
