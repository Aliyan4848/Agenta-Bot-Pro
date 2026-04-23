import gradio as gr
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Professional UI CSS
custom_css = """
:root { --accent: #e2b714; --bg: #0f0f11; --panel: #1a1a1e; }
.gradio-container { max-width: 1000px !important; margin: auto !important; }
.dark body, .dark .gradio-container { background-color: var(--bg) !important; }
#chatbot { height: 65vh !important; border-radius: 12px !important; border: 1px solid #2a2a30 !important; background: var(--panel) !important; }
#send_btn { background-color: var(--accent) !important; color: #000 !important; font-weight: bold !important; }
"""

def predict(message, history, system_prompt, temperature):
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    
    for msg in history:
        content = msg['content']
        text = content[0]['text'] if isinstance(content, list) else content
        messages.append({"role": msg['role'], "content": text})
    
    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=temperature,
            stream=True
        )

        partial_message = ""
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                partial_message += chunk.choices[0].delta.content
                yield [{"type": "text", "text": partial_message}]
                
    except Exception as e:
        yield [{"type": "text", "text": f"⚠️ API Error: {str(e)}"}]

# FIXED: 'title' goes here in Blocks, not in launch()
with gr.Blocks(title="Agenta Bot") as demo:
    gr.HTML("<h1 style='text-align:center; color:#e2b714;'>🤖 Agenta Bot Pro</h1>")
    
    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(elem_id="chatbot")
            
            with gr.Row():
                txt = gr.Textbox(show_label=False, placeholder="Message Agenta Bot...", scale=8, container=False)
                submit_btn = gr.Button("Send", variant="primary", elem_id="send_btn", scale=1)
                
            clear_btn = gr.ClearButton([txt, chatbot], value="🗑️ Clear Chat")

        with gr.Column(scale=1):
            with gr.Accordion("⚙️ Settings", open=True):
                system_prompt = gr.Textbox(label="System Prompt", value="You are a helpful AI assistant.", lines=3)
                temperature = gr.Slider(minimum=0.0, maximum=2.0, value=0.7, step=0.1, label="Temperature")

    def user_action(user_message, history):
        if not user_message.strip(): return "", history
        return "", history + [{"role": "user", "content": [{"type": "text", "text": user_message}]}]

    def bot_action(history, sys_prompt, temp):
        user_msg = history[-1]['content'][0]['text']
        prev_history = history[:-1] 
        history.append({"role": "assistant", "content": [{"type": "text", "text": ""}]})
        
        for chunk in predict(user_msg, prev_history, sys_prompt, temp):
            history[-1]['content'] = chunk
            yield history

    txt.submit(user_action, [txt, chatbot], [txt, chatbot], queue=False).then(
        bot_action, [chatbot, system_prompt, temperature], chatbot
    )
    submit_btn.click(user_action, [txt, chatbot], [txt, chatbot], queue=False).then(
        bot_action, [chatbot, system_prompt, temperature], chatbot
    )

if __name__ == "__main__":
    # Removed 'title' from here to fix the TypeError
    demo.launch(css=custom_css, theme=gr.themes.Base())
