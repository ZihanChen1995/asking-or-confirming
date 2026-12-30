"""Menu first: measures and a simulated user for multiple-choice clarifying questions of AI agents.

Companion code of "Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions".
"""
from .rates import AnswerRates, first_option_rule, POPULATIONS, TYPED_CODES
from .simulator import MenuFirstUser
from . import scoring, prompts

__all__ = ["AnswerRates", "MenuFirstUser", "first_option_rule", "scoring", "prompts", "POPULATIONS", "TYPED_CODES"]
__version__ = "1.0.0"
