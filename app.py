from flask import Flask, render_template, jsonify, request
from src.helper import hugging_face_ebeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from typing import Dict
from dotenv import load_dotenv
from src.prompt import system_prompt
import os
import logging
import re
import markdown
from markupsafe import Markup

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Global store for chat histories
store: Dict[str, BaseChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Get or create a chat message history for a given session."""
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
        logger.info(f"Created new chat history for session: {session_id}")
    return store[session_id]

def format_response(text: str) -> str:
    """Format the response text to HTML with proper formatting."""
    # Convert markdown to HTML
    html = markdown.markdown(text, extensions=[
        'markdown.extensions.extra',
        'markdown.extensions.nl2br',
        'markdown.extensions.sane_lists'
    ])
    
    # Additional formatting for better readability
    # Make sure bullet points are properly formatted
    html = re.sub(r'<ul>', '<ul class="formatted-list">', html)
    html = re.sub(r'<ol>', '<ol class="formatted-list">', html)
    
    # Add spacing around paragraphs
    html = re.sub(r'<p>', '<p class="formatted-paragraph">', html)
    
    return html

def is_casual_message(message: str) -> bool:
    """Check if the message is a casual greeting or conversation."""
    casual_patterns = [
        r'^(hi|hello|hey|good morning|good afternoon|good evening)[\s!.]*$',
        r'^(how are you|what\'s up|what are you)[\s\?!.]*$',
        r'^(thanks|thank you|bye|goodbye)[\s!.]*$'
    ]
    
    for pattern in casual_patterns:
        if re.match(pattern, message.lower().strip()):
            return True
    return False

app = Flask(__name__)

# Environment setup (same as before)
API = os.environ.get("API")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not API or not GROQ_API_KEY:
    raise ValueError("Missing required environment variables: API or GROQ_API_KEY")

os.environ['PINECONE_API_KEY'] = API
os.environ['GROQ_API_KEY'] = GROQ_API_KEY

# Initialize components (same as before)
try:
    embeddings = hugging_face_ebeddings()
    index_name = "policy-bot"
    docsearch = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )
    
    retriever = docsearch.as_retriever(
        search_type='similarity',
        search_kwargs={"k": 5, "include_metadata": True}
    )
    
    llm = ChatGroq(
        temperature=0.1,
        model='llama-3.3-70b-versatile',
        api_key=GROQ_API_KEY,
        max_tokens=1024
    )
    
    logger.info("✅ All components initialized successfully")
    
except Exception as e:
    logger.error(f"❌ Initialization failed: {e}")
    raise

# Enhanced prompts for better formatting
history_aware_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given the conversation history and current question, generate a search query to find relevant information."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

# Updated response prompt that encourages formatting
response_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant. When responding:

FORMATTING GUIDELINES:
- Use **bold text** for important terms, policies, or key points
- Use bullet points (•) or numbered lists for multiple items
- Use line breaks to separate different topics
- Structure your response with clear paragraphs
- Use headers with ** when explaining different sections

RESPONSE STRUCTURE:
- Start with a direct answer
- Provide details in organized format
- Use examples when helpful
- End with follow-up questions if appropriate

Example formatting:
**Policy Overview:**
The leave policy includes:
• **Annual Leave**: 21 days per year
• **Sick Leave**: Up to 10 days with medical certificate
• **Family Leave**: 3 days per year

For more specific information about **application procedures**, please let me know!"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", """
Question: {input}

Context: {context}

Please provide a well-formatted, structured response using the formatting guidelines above.
""")
])

# Create chains (same structure as before)
try:
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, history_aware_prompt
    )
    
    question_answer_chain = create_stuff_documents_chain(llm, response_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )
    
    logger.info("✅ All chains initialized successfully")
    
except Exception as e:
    logger.error(f"❌ Chain initialization failed: {e}")
    raise

@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get", methods=["POST"])
def chat():
    """Handle chat messages with formatting support."""
    try:
        msg = request.form.get('msg', '').strip()
        session_id = request.form.get('session_id', 'default-session')
        
        if not msg:
            return jsonify({"error": "Please enter a message."}), 400
        
        if len(msg) > 2000:
            return jsonify({"error": "Message too long. Please keep it under 2000 characters."}), 400
        
        logger.info(f"📝 Processing message for session {session_id}: {msg[:100]}...")
        
        # Handle casual messages
        if is_casual_message(msg):
            casual_responses = {
                'hi': "**Hello!** 👋 I'm here to help you with any questions you might have. What can I assist you with today?",
                'hello': "**Hi there!** How can I help you today?",
                'hey': "**Hey!** What would you like to know?",
                'how are you': "I'm doing well, thank you for asking! 😊 I'm here and ready to help with any questions you have.",
                'thanks': "**You're welcome!** Feel free to ask if you need anything else.",
                'bye': "**Goodbye!** Have a great day! 👋"
            }
            
            for key, response in casual_responses.items():
                if key in msg.lower():
                    formatted_response = format_response(response)
                    logger.info(f"✅ Returning casual response for: {key}")
                    return jsonify({"answer": formatted_response, "formatted": True})
        
        # Process with full RAG chain
        logger.info("🔄 Processing with RAG chain...")
        response = conversational_rag_chain.invoke(
            {"input": msg},
            config={"configurable": {"session_id": session_id}}
        )
        
        answer = response.get("answer", "I apologize, but I couldn't generate a proper response. Please try rephrasing your question.")
        
        # Format the response
        formatted_answer = format_response(answer)
        
        # Log context usage
        context_docs = response.get("context", [])
        logger.info(f"📚 Used {len(context_docs)} context documents for response")
        logger.info(f"✅ Returning formatted response: {formatted_answer[:100]}...")
        
        return jsonify({"answer": formatted_answer, "formatted": True})
        
    except Exception as e:
        logger.error(f"❌ Error processing message: {e}")
        import traceback
        traceback.print_exc()  # Print full error traceback
        
        error_msg = format_response("**Sorry!** I encountered an error while processing your message. Please try again in a moment. 🔄")
        return jsonify({"answer": error_msg, "formatted": True}), 500

@app.route("/clear_history", methods=["POST"])
def clear_history():
    """Clear chat history for a session."""
    try:
        session_id = request.form.get('session_id', 'default-session')
        if session_id in store:
            store[session_id].clear()
            logger.info(f"🗑️ Cleared history for session: {session_id}")
            return jsonify({"message": "Chat history cleared successfully"})
        return jsonify({"message": "No history found for this session"})
    except Exception as e:
        logger.error(f"❌ Error clearing history: {e}")
        return jsonify({"error": "Failed to clear history"}), 500

@app.route("/health")
def health_check():
    return jsonify({"status": "healthy", "message": "Chatbot is running properly"})

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8001, debug=True)