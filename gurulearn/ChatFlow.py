"""
ChatFlow - Conversational flow management for chatbots.

Provides a simple way to create guided conversations with branching logic,
data filtering, and session management.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd


class FlowResponse(TypedDict, total=False):
    """Response structure from flow processing."""
    message: str
    suggestions: list[str]
    completed: bool
    results: list[dict[str, Any]]


@dataclass
class SessionState:
    """State for a user session."""
    step: int = 0
    selections: dict[str, str | None] = field(default_factory=dict)
    completed: bool = False
    personal_info: dict[str, str] = field(default_factory=dict)
    prompted: bool = False


def _normalize(value: Any) -> str | None:
    """Normalise a cell or user input for case/whitespace-insensitive matching."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


class FlowBot:
    """
    A conversational flow bot for guided data exploration and booking.
    
    Args:
        data: DataFrame containing the data to filter through
        data_dir: Directory for saving user session data (default: 'user_data')
        
    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     'category': ['A', 'A', 'B'],
        ...     'name': ['Item1', 'Item2', 'Item3'],
        ...     'price': [10, 20, 15]
        ... })
        >>> bot = FlowBot(df)
        >>> bot.add('category', 'Select a category:')
        >>> bot.finish('name', 'price')
        >>> response = bot.process('user123', '')
    """

    def __init__(self, data: pd.DataFrame | str | Path | list, data_dir: str | Path = "user_data"):
        if not isinstance(data, pd.DataFrame):
            from .io import read

            data = read(data)  # CSV, Excel, JSON, list of dicts ...
        data = data.reset_index(drop=True)  # unique labels for row lookups
        self.df = data.copy()
        self.df_display = data.copy()
        self.data_dir = Path(data_dir)

        # Normalised copy used for matching. Every column is converted (not
        # only ``object`` ones): numeric columns must match typed input, and
        # pandas 3 stores text as the ``str`` dtype rather than ``object``.
        self.df_clean = pd.DataFrame(
            {col: [_normalize(v) for v in data[col]] for col in data.columns},
            index=data.index,
            dtype=object,
        )
        
        self.flow: list[dict[str, Any]] = []
        self.prompts: dict[str, str] = {}
        self.result_columns: list[str] = []
        self.sessions: dict[str, SessionState] = {}
        self.personal_info_fields: dict[str, dict[str, Any]] = {}
        self.chat_history: dict[str, list[dict[str, Any]]] = {}

    def add_personal_info(self, field_name: str, prompt: str, required: bool = True) -> "FlowBot":
        """
        Add a personal information field to collect from the user.
        
        Args:
            field_name: Name of the field to collect
            prompt: Question to ask the user
            required: Whether the field is required
            
        Returns:
            Self for method chaining
        """
        self.personal_info_fields[field_name] = {
            "prompt": prompt,
            "required": required
        }
        return self

    def add(self, field: str, prompt: str, required: bool = True) -> "FlowBot":
        """
        Add a step to the conversation flow.
        
        Args:
            field: Column name in the DataFrame to filter on
            prompt: Question to ask the user
            required: Whether a selection is required
            
        Returns:
            Self for method chaining
            
        Raises:
            ValueError: If field is not in the DataFrame
        """
        if field not in self.df.columns:
            raise ValueError(f"Column '{field}' not found in dataset. Available: {list(self.df.columns)}")
        
        self.flow.append({
            "field": field,
            "required": required
        })
        self.prompts[field] = prompt
        return self

    def finish(self, *result_columns: str) -> "FlowBot":
        """
        Set which columns to display in the final results.
        
        Args:
            *result_columns: Column names to include in results
            
        Returns:
            Self for method chaining
            
        Raises:
            ValueError: If no columns specified or column not found
        """
        if not result_columns:
            raise ValueError("At least one result column must be specified")
        
        for column in result_columns:
            if column not in self.df.columns:
                raise ValueError(f"Column '{column}' not found in dataset. Available: {list(self.df.columns)}")
        
        self.result_columns = list(result_columns)
        return self

    def validate(self) -> list[str]:
        """
        Validate the flow configuration.
        
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        if not self.flow:
            errors.append("No flow steps defined. Use add() to add steps.")
        
        if not self.result_columns:
            errors.append("No result columns defined. Use finish() to set result columns.")
        
        return errors

    def get_suggestions(self, user_id: str) -> list[str]:
        """
        Get available options based on current session state.
        
        Args:
            user_id: User identifier
            
        Returns:
            List of available option strings
        """
        session = self.sessions.get(user_id)
        if not session:
            return []
        
        current_step = session.step
        if current_step >= len(self.flow):
            return []
        
        filtered = self._filtered(session, upto_step=current_step)
        current_field = self.flow[current_step]["field"]

        # Unique options in data order, shown with their original spelling
        options: list[str] = []
        seen: set[str] = set()
        for idx, key in filtered[current_field].items():
            if key is None or key in seen:
                continue
            seen.add(key)
            options.append(str(self.df_display.at[idx, current_field]).strip())
        return options

    def _filtered(self, session: SessionState, upto_step: int | None = None) -> pd.DataFrame:
        """Rows of the normalised data that match the session's selections."""
        steps = self.flow if upto_step is None else self.flow[:upto_step]
        mask = pd.Series(True, index=self.df_clean.index)
        for step in steps:
            field_name = step["field"]
            value = session.selections.get(field_name)
            if value is not None:
                mask &= self.df_clean[field_name] == value
        return self.df_clean[mask]

    def _log_interaction(self, user_id: str, user_input: str, bot_response: str | None) -> None:
        """Log an interaction to chat history."""
        if user_id not in self.chat_history:
            self.chat_history[user_id] = []
        
        if bot_response is not None or user_input:
            self.chat_history[user_id].append({
                "user_input": user_input,
                "bot_response": bot_response
            })

    def process(self, user_id: str, text: str) -> FlowResponse:
        """
        Process user input and return the next response.
        
        Args:
            user_id: User identifier
            text: User's input text
            
        Returns:
            FlowResponse with message, suggestions, and optionally results
        """
        # Initialize session if needed
        if user_id not in self.sessions:
            self.sessions[user_id] = SessionState()
            self.chat_history[user_id] = []
        
        session = self.sessions[user_id]
        
        # Reset if completed
        if session.completed:
            self.reset_session(user_id)
            session = self.sessions[user_id]

        # Collect personal info first
        if len(session.personal_info) < len(self.personal_info_fields):
            return self._collect_personal_info(user_id, text)

        current_step = session.step
        if current_step >= len(self.flow):
            return self._finalize_response(user_id)

        current_field = self.flow[current_step]["field"]
        required = self.flow[current_step]["required"]

        text = "" if text is None else str(text)

        # First contact with an empty message: just ask the first question
        if not text.strip() and not session.prompted:
            session.prompted = True
            message = self.prompts[current_field]
            suggestions = self.get_suggestions(user_id)
            self._log_interaction(user_id, "", message)
            return FlowResponse(message=message, suggestions=suggestions)
        session.prompted = True

        # Handle empty input
        if not text.strip():
            if required:
                suggestions = self.get_suggestions(user_id)
                message = f"This field is required. Please choose from: {', '.join(suggestions)}"
                self._log_interaction(user_id, "", message)
                return FlowResponse(message=message, suggestions=suggestions)
            else:
                session.selections[current_field] = None
                session.step += 1
        else:
            # Validate input
            cleaned_input = _normalize(text)
            suggestions = self.get_suggestions(user_id)
            available = {_normalize(x) for x in suggestions}
            
            if cleaned_input not in available:
                if required:
                    message = f"Invalid option. Please choose from: {', '.join(suggestions)}"
                    self._log_interaction(user_id, text, message)
                    return FlowResponse(message=message, suggestions=suggestions)
                else:
                    session.selections[current_field] = None
                    session.step += 1
            else:
                # Valid input - store the normalised value and advance
                session.selections[current_field] = cleaned_input
                session.step += 1

        # Check if flow is complete
        if session.step >= len(self.flow):
            self._log_interaction(user_id, text, self._generate_final_message(user_id))
            return self._finalize_response(user_id)

        # Return next prompt
        next_field = self.flow[session.step]["field"]
        next_prompt = self.prompts[next_field]
        suggestions = self.get_suggestions(user_id)
        
        self._log_interaction(user_id, text, next_prompt)
        return FlowResponse(message=next_prompt, suggestions=suggestions)

    def _collect_personal_info(self, user_id: str, text: str) -> FlowResponse:
        """Collect personal information from the user."""
        session = self.sessions[user_id]
        session.prompted = True
        personal_info = session.personal_info
        fields = list(self.personal_info_fields.keys())
        
        for i, field_name in enumerate(fields):
            if field_name not in personal_info:
                info = self.personal_info_fields[field_name]
                
                if not text.strip():
                    if i == 0:
                        self._log_interaction(user_id, "", info["prompt"])
                    return FlowResponse(message=info["prompt"], suggestions=[])
                else:
                    personal_info[field_name] = text.strip()
                    
                    if i + 1 < len(fields):
                        next_field = fields[i + 1]
                        next_prompt = self.personal_info_fields[next_field]["prompt"]
                        self._log_interaction(user_id, text, next_prompt)
                        return FlowResponse(message=next_prompt, suggestions=[])
                    else:
                        # All personal info collected, start flow
                        session.step = 0
                        session.prompted = True
                        if self.flow:
                            first_prompt = self.prompts[self.flow[0]["field"]]
                            self._log_interaction(user_id, text, first_prompt)
                            return FlowResponse(
                                message=first_prompt,
                                suggestions=self.get_suggestions(user_id)
                            )
                        else:
                            return self._finalize_response(user_id)
        
        return self.process(user_id, "")

    def _generate_final_message(self, user_id: str) -> str:
        """Generate the final results message."""
        session = self.sessions[user_id]
        results = self.df_display.loc[self._filtered(session).index]
        columns = self.result_columns or list(self.df_display.columns)
        
        if len(results) == 0:
            return "No results found matching your criteria"
        
        final_message = f"Found {len(results)} matching options:\n"
        for _, row in results.iterrows():
            result_items = [f"{col}: {row[col]}" for col in columns]
            final_message += f"- {' | '.join(result_items)}\n"
        
        return final_message

    def _finalize_response(self, user_id: str) -> FlowResponse:
        """Generate final results and mark session as complete."""
        session = self.sessions[user_id]
        results = self.df_display.loc[self._filtered(session).index]
        columns = self.result_columns or list(self.df_display.columns)
        final_message = self._generate_final_message(user_id)
        
        response = FlowResponse(
            completed=True,
            results=json.loads(results[columns].to_json(orient="records")),
            message=final_message
        )
        
        session.completed = True
        self._save_to_json(user_id)
        return response

    def _save_to_json(self, user_id: str) -> None:
        """Save chat history and personal info to a JSON file."""
        session = self.sessions[user_id]
        data_to_save = {
            "personal_info": session.personal_info,
            "selections": session.selections,
            "chat_history": self.chat_history.get(user_id, [])
        }
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Never let a user id escape data_dir (e.g. "../../etc/x")
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", str(user_id)).strip(".") or "user"
        file_path = self.data_dir / f"{safe_name}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False, default=str)

    def reset_session(self, user_id: str) -> None:
        """Reset a user's session to start fresh."""
        self.sessions[user_id] = SessionState()
        self.chat_history[user_id] = []

    def get_session_data(self, user_id: str) -> dict[str, Any] | None:
        """
        Get current session data for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Session data dict or None if no session exists
        """
        if user_id not in self.sessions:
            return None
        
        session = self.sessions[user_id]
        return {
            "step": session.step,
            "selections": session.selections,
            "completed": session.completed,
            "personal_info": session.personal_info,
            "chat_history": self.chat_history.get(user_id, [])
        }

    def export_history(self, user_id: str, format: str = "json") -> str | pd.DataFrame:
        """
        Export chat history in various formats.
        
        Args:
            user_id: User identifier
            format: Output format ('json' or 'dataframe')
            
        Returns:
            JSON string or DataFrame depending on format
        """
        history = self.chat_history.get(user_id, [])
        
        if format == "dataframe":
            return pd.DataFrame(history)
        else:
            return json.dumps(history, indent=2, ensure_ascii=False)
