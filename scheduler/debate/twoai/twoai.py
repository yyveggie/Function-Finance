from colorama import Fore, Style
from langchain.schema import HumanMessage, SystemMessage
from . import AgentDetails, Agent

class TWOAI:
    """
    Class representing an AI that can engage in a conversation with another AI.

        ai_details (AIDetails): Details of the AI including name and objective.
        model (str): The model used by the AI.
        system_prompt (str): The prompt for the AI conversation system.
        max_tokens (int): The maximum number of tokens to generate in the AI response.
        num_context (int): The number of previous messages to consider in the AI response.
        extra_stops (list): Additional stop words to include in the AI response.
        exit_word (str): The exit word to use in the AI response. Defaults to "<DONE!>".
        max_exit_words (int): The maximum number of exit words to include in the AI responses for the conversation to conclude. Defaults to 2.
        max_rounds (int): Hard cap on debate turns, so a debate that never reaches consensus still ends. Defaults to 10.
    """
    def __init__(
            self,
            agent_details: AgentDetails,
            system_prompt: str,
            max_tokens: int=4094,
            num_context: int=4094,
            extra_stops: list[str] = [],
            exit_word: str = "<DONE!>",
            temperature: float = 0.7,
            max_exit_words: int = 2,
            max_rounds: int = 10,
            max_empty_retries: int = 3,
        ) -> None:
        self.agent_details = agent_details
        self.max_tokens = max_tokens
        self.num_context = num_context
        self.extra_stops = extra_stops
        self.temperature = temperature

        self.messages = ""
        self.current_agent = agent_details[0]

        self.exit_word = exit_word
        self.exit_word_count = 0
        self.max_exit_words = max_exit_words
        self.max_rounds = max_rounds
        self.max_empty_retries = max_empty_retries

        self.models = {agent['name']: agent['model'] for agent in agent_details}

    def bot_say(self, msg: str, color: str = Fore.LIGHTGREEN_EX):
        print(color + msg.strip() + "\t\t" + Style.RESET_ALL )

    def get_opposite_ai(self) -> Agent:
        if self.current_agent['name'] == self.agent_details[0]['name']:
            return self.agent_details[1]
        return self.agent_details[0]

    def initial_analysis(self, agent: Agent, ticker, user_knowledge, image_data) -> str:
        """每个分析师用自己的模型、自己的 objective 先独立读一遍图。"""
        context = f"Stock: {ticker}\n"
        if user_knowledge:
            context += f"User's financial background: {'; '.join(user_knowledge)}\n"
        text = [
            SystemMessage(content=agent['objective']),
            HumanMessage(
                content=[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}",  # noqa: E501 # type: ignore
                        },
                    },
                    {"type": "text", "text": context + agent['user_prompt']},
                ]
            )
        ]
        response = self.models[agent['name']].invoke(text)
        return response.content.strip()

    def next_response(self, show_output: bool = False) -> str:
        """当前发言方基于完整辩论记录回应一轮，然后轮到对方。"""
        if len(self.agent_details) < 2:
            raise Exception("Not enough AI details provided")

        current_model = self.models[self.current_agent['name']]
        messages = [
            SystemMessage(content=self.current_agent['objective']),
            HumanMessage(content=self.messages)
        ]

        if show_output:
            print(Fore.YELLOW + f"{self.current_agent['name']} is thinking..." + Style.RESET_ALL, end='\r')

        text = ""
        for _ in range(self.max_empty_retries):
            text = current_model.invoke(messages).content.strip()
            if text:
                break
            print(Fore.RED + f"Error: {self.current_agent['name']} response was empty, trying again." + Style.RESET_ALL)
        if not text:
            raise RuntimeError(f"{self.current_agent['name']} returned empty responses {self.max_empty_retries} times")

        if not text.startswith(self.current_agent['name'] + ": "):
            text = self.current_agent['name'] + ": " + text
        self.messages += text + "\n"

        if show_output:
            print("\x1b[K", end="")  # remove "thinking..." message
            if self.agent_details.index(self.current_agent) == 0:
                self.bot_say(text)
            else:
                self.bot_say(text, Fore.BLUE)

        self.current_agent = self.get_opposite_ai()
        return text

    def start_conversation(self, ticker, user_knowledge, image_data) -> str:
        """返回完整的辩论记录（两份初始分析 + 每轮发言）。"""
        # 第 0 轮：两位分析师各自独立分析，结果只写入辩论记录一次
        for agent in self.agent_details:
            analysis = self.initial_analysis(agent, ticker, user_knowledge, image_data)
            self.messages += f"{agent['name']}: {analysis}\n"
        self.current_agent = self.agent_details[0]

        try:
            for _ in range(self.max_rounds):
                res = self.next_response(show_output=True)
                if self.exit_word in res:
                    self.exit_word_count += 1
                if self.exit_word_count >= self.max_exit_words:
                    print(Fore.RED + "The conversation was concluded..." + Style.RESET_ALL)
                    break
            else:
                print(Fore.RED + f"No consensus after {self.max_rounds} rounds, stopping." + Style.RESET_ALL)
        except KeyboardInterrupt:
            print(Fore.RED + "Closing Conversation..." + Style.RESET_ALL)
        return self.messages
