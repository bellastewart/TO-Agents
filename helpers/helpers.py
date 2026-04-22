import os, json


def load_checkpoint(manager, filename="autogen_checkpoint.json"):
    """
    Restore an AutoGen GroupChatManager from a saved checkpoint file.
    Restores only the global message history + next speaker name.
    """
    if not os.path.exists(filename):
        print(f"⚠️ No checkpoint found at {filename}")
        return None

    with open(filename, "r") as f:
        state = json.load(f)

    # Restore chat messages directly
    manager.groupchat.messages = state.get("messages", [])
    
    # CRITICAL: Also populate each agent's internal message storage
    for agent in manager.groupchat.agents:
        if hasattr(agent, '_oai_messages'):
            # Initialize the manager key if it doesn't exist
            if manager not in agent._oai_messages:
                agent._oai_messages[manager] = []
            # Copy all checkpoint messages to each agent
            agent._oai_messages[manager] = state.get("messages", []).copy()

    # Map next_speaker name → agent object
    next_name = state.get("next_speaker", None)
    next_agent = None
    if next_name:
        for a in manager.groupchat.agents:
            if a.name == next_name:
                next_agent = a
                break

    print(f"♻️ Checkpoint restored from {filename}. Next speaker: {next_name}")
    return next_agent


def save_checkpoint(manager, filename="autogen_checkpoint.json", next_speaker=None):
    """
    Save AutoGen GroupChatManager state.
    Only global messages + next_speaker are needed.
    """

    # Convert next_speaker to name safely
    speaker_name = None
    if next_speaker:
        speaker_name = getattr(next_speaker, "name", None)
        if speaker_name is None and isinstance(next_speaker, str):
            speaker_name = next_speaker

    state = {
        "messages": manager.groupchat.messages,
        "next_speaker": speaker_name,
    }

    with open(filename, "w") as f:
        json.dump(state, f, indent=2)

    print(f"💾 Checkpoint saved to {filename} (next speaker: {speaker_name})")


def get_sender(msg):
    return msg.get("sender") or msg.get("from") or msg.get("name")


def run_until_first_to_agent_and_save(user_proxy, manager, q_list, save_path="autogen_checkpoint.json"):
    """Run conversation until to_agent speaks once, then save checkpoint."""

    if isinstance(q_list, str):
        q_list = [q_list]
    
    for i, q_ in enumerate(q_list):
        print(f"➡️ Running query {i+1}/{len(q_list)}")
        manager.groupchat.messages = []
        
        try:
            # Run the conversation and capture the result
            chat_result = user_proxy.initiate_chat(manager, message=q_)
            
            # Try multiple places where messages might be stored
            messages = None
            
            if hasattr(chat_result, 'chat_history') and chat_result.chat_history:
                messages = chat_result.chat_history
                print(f"🔍 Found {len(messages)} messages in chat_result.chat_history")
            elif manager.groupchat.messages:
                messages = manager.groupchat.messages
                print(f"🔍 Found {len(messages)} messages in manager.groupchat.messages")
            elif hasattr(user_proxy, 'chat_messages') and manager in user_proxy.chat_messages:
                messages = user_proxy.chat_messages[manager]
                print(f"🔍 Found {len(messages)} messages in user_proxy.chat_messages")
            
            if not messages:
                print("⚠️ Could not find messages anywhere!")
                continue
            
            # Check if to_agent spoke
            to_agent_spoke = any(
                (msg.get("sender") == "to_agent" or msg.get("name") == "to_agent")
                for msg in messages
            )
            
            print(f"\n🔍 to_agent spoke: {to_agent_spoke}")
            
            if to_agent_spoke:
                # Restore messages to manager before saving
                manager.groupchat.messages = messages
                save_checkpoint(manager, save_path, next_speaker="vllm_agent")
                print("🧭 Saved checkpoint after to_agent, before vllm_agent.")
            else:
                print("⚠️ to_agent did not speak, no checkpoint saved.")
                
        except Exception as e:
            print(f"⚠️ Exception during chat (this may be normal): {e}")
            # Even if there's an exception, try to save if messages exist
            if hasattr(chat_result, 'chat_history') and chat_result.chat_history:
                messages = chat_result.chat_history
                if any((msg.get("sender") == "to_agent" or msg.get("name") == "to_agent") for msg in messages):
                    manager.groupchat.messages = messages
                    save_checkpoint(manager, save_path, next_speaker="vllm_agent")
                    print("🧭 Saved checkpoint after exception.")


def resume_from_checkpoint(manager, checkpoint_path="autogen_checkpoint.json"):
    """Resume conversation from saved checkpoint, starting with vllm_agent."""
    next_agent = load_checkpoint(manager, checkpoint_path)
    
    if next_agent is None:
        print(f"⚠️ Could not load checkpoint or find next agent")
        return
    
    print(f"🔄 Resuming from checkpoint. Next speaker: {next_agent.name}\n")
    
    current_speaker = next_agent
    
    while current_speaker is not None:
        print(f"Next speaker: {current_speaker.name}\n")
        
        try:
            # Generate reply
            reply = current_speaker.generate_reply(
                messages=manager.groupchat.messages,
                sender=manager
            )
            
            if reply is None:
                print(f"⚠️ {current_speaker.name} returned None")
                break
            
            # Extract content
            if isinstance(reply, dict):
                content = reply.get("content", "")
                if not content:
                    import json
                    content = json.dumps(reply)
            else:
                content = str(reply)
            
            # Print output
            print(f"{current_speaker.name} (to chat_manager):\n")
            print(content)
            print("\n" + "-" * 80 + "\n")
            
            # Create message in exact format
            message = {
                "content": content,
                "name": current_speaker.name,
                "role": "user"
            }
            
            # Update both groupchat messages and each agent's internal storage
            manager.groupchat.messages.append(message)
            
            for agent in manager.groupchat.agents:
                if hasattr(agent, '_oai_messages') and manager in agent._oai_messages:
                    agent._oai_messages[manager].append(message)
            
            # Get next speaker
            next_speaker = manager.groupchat.speaker_selection_method(
                current_speaker,
                manager.groupchat
            )
            
            if next_speaker is None:
                print("No eligible speaker found. Terminating the conversation.")
                break
            
            current_speaker = next_speaker
            
        except Exception as e:
            print(f"⚠️ Exception: {e}")
            import traceback
            traceback.print_exc()
            break
    
    print("✅ Conversation resumed and completed")

    
def run_full_queries(user_proxy, manager, q_list):
    """
    Run a full list of queries through user_proxy without saving checkpoints.

    Args:
        user_proxy: The agent that initiates the queries.
        manager: autogen.GroupChatManager instance.
        q_list: List of query strings to send.

    Returns:
        results: List of results returned by user_proxy.initiate_chat().
    """
    results = []
    for i, q_ in enumerate(q_list):
        print(f"➡️ Running query {i+1}/{len(q_list)}")
        result = user_proxy.initiate_chat(manager, message=q_)
        results.append(result)
    return results
