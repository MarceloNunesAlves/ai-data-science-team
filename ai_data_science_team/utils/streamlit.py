"""
Streamlit helpers for the apps in `apps/`.

`StreamlitChatMessageHistory` used to come from `langchain_community`, which is
being sunset (see langchain-ai/langchain-community#674) and emits a
`DeprecationWarning` on import. There is no standalone integration package for
this class, so it lives here — it is a thin wrapper over `st.session_state`.
"""

from __future__ import annotations

from typing import List

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage


class StreamlitChatMessageHistory(BaseChatMessageHistory):
    """
    Chat message history stored in Streamlit's session state.

    Args:
        key: Key used in `st.session_state` to store the messages.
    """

    def __init__(self, key: str = "langchain_messages"):
        try:
            import streamlit as st
        except ImportError as e:
            raise ImportError(
                "Unable to import streamlit, please run `pip install streamlit`."
            ) from e

        if key not in st.session_state:
            st.session_state[key] = []
        self._messages = st.session_state[key]
        self._key = key

    @property
    def messages(self) -> List[BaseMessage]:
        """Retrieve the current list of messages."""
        return self._messages

    @messages.setter
    def messages(self, value: List[BaseMessage]) -> None:
        """Set the messages list with a new value."""
        import streamlit as st

        st.session_state[self._key] = value
        self._messages = st.session_state[self._key]

    def add_message(self, message: BaseMessage) -> None:
        """Add a message to the session memory."""
        self.messages.append(message)

    def clear(self) -> None:
        """Clear session memory."""
        self.messages.clear()
