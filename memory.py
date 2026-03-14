from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_anthropic import ChatAnthropic

# ═══════════════════════════════
# SESSION STORE
# ═══════════════════════════════

# Each session_id gets its own conversation history
session_store = {}

def get_session(session_id: str) -> ChatMessageHistory:
    """
    Get or create a chat history for a session.
    Each session_id = one conversation thread.
    """
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
        print(f"[MEMORY] New session created: {session_id}")
    return session_store[session_id]


def clear_session(session_id: str):
    """
    Clear conversation history for a session.
    """
    if session_id in session_store:
        del session_store[session_id]
        print(f"[MEMORY] Session cleared: {session_id}")


def get_all_sessions() -> list:
    """
    List all active session IDs.
    """
    return list(session_store.keys())


# ═══════════════════════════════
# MEMORY CHAIN
# ═══════════════════════════════

def build_memory_chain(llm: ChatAnthropic):
    """
    Build a chain with conversation memory.
    Used for the final answer generation step.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert AI assistant specializing in 
         financial policies, compliance regulations, and legal documents.
         
         You have access to relevant context from the uploaded documents.
         Answer questions accurately and cite the context when possible.
         If the answer is not in the context, say so clearly.
         
         Always be precise — this information may be used for 
         compliance decisions."""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Context from documents:\n{context}\n\nQuestion: {question}")
    ])

    chain = prompt | llm | StrOutputParser()

    chain_with_memory = RunnableWithMessageHistory(
        chain,
        get_session,                      # use our session store
        input_messages_key="question",
        history_messages_key="history"
    )

    return chain_with_memory