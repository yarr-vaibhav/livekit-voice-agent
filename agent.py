
import logging 
import datetime
from dotenv import load_dotenv
from livekit.agents import (
    Agent, AgentSession, JobContext,
    AgentServer, TurnHandlingOptions,
    EndpointingOptions, tts, llm, stt, inference,
    InterruptionOptions, room_io, function_tool,
    RunContext, ToolError, mcp
    )

from livekit import agents
from livekit.plugins import silero, noise_cancellation, sarvam, deepgram
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from agno.tools.websearch import WebSearchTools
load_dotenv()

class VoiceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
            You are a male helpful voice assistant.
            Talk to the user in the language they speak. Use the tools provided to get the current time.
            """,
            tools=[]
        )


    @function_tool
    async def get_current_time(self, ctx: RunContext) -> str:
        """Get the current time."""
        return datetime.datetime.now().strftime("%H:%M:%S")


server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        stt=stt.FallbackAdapter(
            [
                # inference.stt("openai/gpt-4o-mini",),
                deepgram.STT(model="nova-3"),
                sarvam.STT(language="hi-IN")
            ]),
        tts= tts.FallbackAdapter(
            [
                # inference.tts("openai/gpt-4o-mini",),
                deepgram.TTS(model="aura-2-andromeda-en"),
                sarvam.TTS(model="bulbul:v2", speaker="arya",target_language_code="en-IN"),

            ]),
        llm=llm.FallbackAdapter(
            [
                inference.LLM("openai/gpt-4o-mini",),
                # sarvam.LLM(model="sarvam-105b",),
                inference.LLM("google/gemini-2.5-flash"),
            ]),
        vad= silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
        ))
    await session.start(
        agent = VoiceAgent(),
        room = ctx.room,
        record=True,
        room_options = room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),
            )
        )
    )
    await ctx.connect()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)