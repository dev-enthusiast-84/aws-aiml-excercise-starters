"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude Haiku 4.5 - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.

Commands:
  python src/agent_orchestrator.py test            # 3 scenarios, local run, traced to X-Ray
  python src/agent_orchestrator.py chat            # interactive terminal chat
  python src/agent_orchestrator.py deploy          # Tasks 3-6 deployment pipeline (uses the AgentCore CLI)
  python src/agent_orchestrator.py invoke "<msg>"  # call the deployed AgentCore Runtime
  python src/agent_orchestrator.py serve           # HTTP server (what AgentCore Runtime runs)

Deployment uses the AgentCore CLI (`agentcore`, npm package @aws/agentcore,
https://github.com/aws/agentcore-cli) through the pre-written helper
src/agentcore_cli.py - see the README for the prerequisites (Node.js 20+, uv).
"""

import boto3
import json
import time
import os
import sys
import uuid
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)

# ─────────────────────────────────────────────────────
# OBSERVABILITY
# ─────────────────────────────────────────────────────
# `tool` is the Strands @tool decorator wrapped so that every tool call is
# recorded as an X-Ray subsegment (the orchestrator's route_to_* tools become
# the worker-agent nodes on the X-Ray Service Map) and logged at INFO level.
# Use it exactly like `strands.tool`:  @tool  above each tool function.
from agent_observability import (
    tool, tracer, setup_logging, flush_logs, print_trace_hint,
    apply_observability_config, wait_for_runtime_ready,
)


# ─────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB. Does NOT make decisions -
    only retrieves data for the OrchestratorAgent to share with downstream agents.
    """

    # TODO: Create a BedrockModel using the WORKER model
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1,
    )

    # TODO: System prompt for the Inventory Agent
    system_prompt = """
    You are the Inventory Agent. Your job is to retrieve order and customer facts from DynamoDB. 
    You should retrieve information accurately and never make eligibility decisions."""

    # TODO: Implement check_order_status
    # NOTE: the Orders table has a COMPOSITE key (customer_id = partition key,
    # order_id = sort key), so a get_item needs BOTH values. That is why this
    # tool takes customer_id as well as order_id.
    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Look up one order in DynamoDB and report its status, product, dates
        and amount. Reports facts only - it does NOT decide return eligibility.

        Args:
            customer_id: The customer's unique identifier (e.g. CUST-001)
            order_id: The order identifier (e.g. ORD-27176)

        Returns:
            Order record (order_id, status, product_name, order_date, price, ...)
            or a not-found message
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        try:
            response = table.get_item(Key={'customer_id': customer_id, 'order_id': order_id})
            item = response.get('Item')
            if not item:
                return {'error': f"Order {order_id} for customer {customer_id} not found."}
            return item
        except ClientError as e:
            logger.error(f"DynamoDB get_item failed: {e}")
            return {'error': f"Failed to retrieve order {order_id} for customer {customer_id}."}

    # TODO: Implement get_customer_tier
    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's tier (Standard or Premium) from DynamoDB.
        Standard customers have a 30-day return window; Premium customers have 60 days.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            Customer profile including tier and account details
        """
        table = dynamodb.Table(config.CUSTOMERS_TABLE)
        try:
            response = table.get_item(Key={'customer_id': customer_id})
            item = response.get('Item')
            if not item:
                return {'error': f"Customer {customer_id} not found."}
            return item
        except ClientError as e:
            logger.error(f"DynamoDB get_item failed: {e}")
            return {'error': f"Failed to retrieve customer {customer_id}."}

    # TODO: Implement list_customer_orders
    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders for a customer from DynamoDB.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            List of all orders with order_id, status, order_date, and amount
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        try:
            response = table.query(
                KeyConditionExpression=Key('customer_id').eq(customer_id)
            )
            items = response.get('Items', [])
            if not items:
                return {'error': f"No orders found for customer {customer_id}."}
            return {'orders': items}
        except ClientError as e:
            logger.error(f"DynamoDB query failed: {e}")
            return {'error': f"Failed to retrieve orders for customer {customer_id}."}

    # TODO: Instantiate and return the Agent
    agent = Agent(
        model = model,
        tools = [check_order_status, get_customer_tier, list_customer_orders],
        system_prompt = system_prompt,
    )
    return agent


# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

# Return windows in days, counted from delivery (customer_tiers policy).
RETURN_WINDOW_DAYS = {'Standard': 30, 'Premium': 60}


def check_return_window(order: dict, tier: str, today: Optional[date] = None) -> dict:
    """
    Decide whether an order is inside the return window for the customer's tier.

    The order's estimated_delivery date (YYYY-MM-DD) is used as the delivery date.
    Returns {'eligible', 'window_days', 'days_since_delivery'}, or {'error'} when
    the tier or the delivery date is unknown.
    """
    window = RETURN_WINDOW_DAYS.get(tier)
    if window is None:
        return {'error': f"Unknown customer tier: {tier!r}."}
    try:
        delivered = datetime.strptime(order['estimated_delivery'], '%Y-%m-%d').date()
    except (KeyError, TypeError, ValueError):
        return {'error': 'Order has no valid delivery date.'}
    today = today or datetime.now(timezone.utc).date()
    days = (today - delivered).days
    return {'eligible': 0 <= days <= window,
            'window_days': window,
            'days_since_delivery': days}


def build_refund_agent() -> Agent:
    """
    Build the Refund Agent.

    Makes return/refund eligibility decisions based on order facts from
    WorkflowState and applies the correct policy window per customer tier.
    """

    # TODO: Create a BedrockModel
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1,
    )

    # TODO: System prompt for the Refund Agent
    system_prompt = """You are a Refund Agent.
    You read facts from WorkflowState (populated by InventoryAgent).
    Return windows are 30 days from delivery for Standard customers and 60 days from delivery for Premium customers.
    Always call get_inventory_context first. Then call initiate_refund with the customer_id, order_id and reason.
    initiate_refund checks the return window itself and returns an error when the order is outside it.
    Report that result as it is. Do not approve a return that initiate_refund refused."""

    # TODO: Implement get_inventory_context
    @tool
    def get_inventory_context(session_id: str) -> dict:
        """
        Read the WorkflowState to access facts gathered by the InventoryAgent.

        Args:
            session_id: The current session identifier

        Returns:
            The inventory_agent field from WorkflowState, or empty dict if not yet set
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {'error': f"WorkflowState for session {session_id} not found."}
        return state.get('inventory_agent', {})

    # TODO: Implement initiate_refund
    @tool
    def initiate_refund(customer_id: str, order_id: str, reason: str) -> dict:
        """
        Initiate a return by updating the order record in DynamoDB.

        Args:
            customer_id: The customer's unique identifier
            order_id: The order to return
            reason: Customer-provided reason for the return

        Returns:
            Confirmation dict with return_reference number and instructions,
            or an 'error' key when the order is not found or is outside the
            return window for the customer's tier (30 days Standard, 60 days Premium)
        """
        orders = dynamodb.Table(config.ORDERS_TABLE)
        customers = dynamodb.Table(config.CUSTOMERS_TABLE)
        try:
            order = orders.get_item(
                Key={'customer_id': customer_id, 'order_id': order_id}).get('Item')
            if not order:
                return {'error': f"Order {order_id} not found for customer {customer_id}."}
            customer = customers.get_item(Key={'customer_id': customer_id}).get('Item')
            if not customer:
                return {'error': f"Customer {customer_id} not found."}

            # Enforce the return window in code, not only in the prompt
            window = check_return_window(order, customer.get('tier'))
            if 'error' in window:
                return {'error': window['error']}
            if not window['eligible']:
                return {
                    'error': (f"Order {order_id} is outside the {window['window_days']}-day "
                              f"return window ({window['days_since_delivery']} days since delivery)."),
                    'window_check': window,
                }

            # Update the order record to mark it as returned
            response = orders.update_item(
                Key={'customer_id': customer_id, 'order_id': order_id},
                UpdateExpression="SET return_status = :status, return_reason = :reason",
                ExpressionAttributeValues={
                    ':status': 'RETURN_INITIATED',
                    ':reason': reason
                },
                ReturnValues="UPDATED_NEW"
            )
            return {
                'message': f"Return initiated for order {order_id}.",
                'return_reference': str(uuid.uuid4()),
                'updated_attributes': response.get('Attributes', {}),
                'window_check': window,
            }
        except ClientError as e:
            logger.error(f"DynamoDB update_item failed: {e}")
            return {'error': f"Failed to initiate return for order {order_id}."}

    # TODO: Instantiate and return the Agent
    agent = Agent(
        model = model,
        tools = [get_inventory_context, initiate_refund],
        system_prompt = system_prompt,
    )
    return agent


# ───────────────────────────────────────────────────────
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# ───────────────────────────────────────────────────────

def build_policy_agent() -> Agent:
    """
    Build the Policy Agent - a multi-agent RAG system.

    Internally creates three specialized retriever sub-agents that run in
    PARALLEL, each querying its own Knowledge Base. The coordinator synthesizes
    the combined results into a complete, grounded policy answer.
    """

    def _build_retriever(domain: str, kb_id: str, collected: dict) -> Agent:
        """
        Build a fresh retriever sub-agent for one Knowledge Base.

        The tool stores the raw passages (with scores) in `collected` so the
        fan-out can rank and deduplicate them. The agent's own text reply is
        not used as the result.
        """
        @tool
        def retrieve_passages(query: str) -> str:
            """Retrieve relevant policy passages from this retriever's knowledge base."""
            passages = retrieve_from_knowledge_base(kb_id, query, top_k=5)
            collected[domain] = passages
            return format_kb_results(passages)

        return Agent(
            model=BedrockModel(
                model_id=config.WORKER_MODEL_ID,
                region_name=config.AWS_REGION,
                temperature=0.0,
            ),
            system_prompt=(
                "You are a policy retrieval agent. Call retrieve_passages exactly once "
                "with the search query, then stop. Do not add commentary."
            ),
            tools=[retrieve_passages],
        )

    @tool
    def search_all_policies(query: str) -> str:
        """
        Query all three policy knowledge bases IN PARALLEL and return combined results.

        Runs the Returns, Shipping and Warranty retriever sub-agents simultaneously,
        then merges, deduplicates and ranks the passages by relevance score.

        Args:
            query: The customer's policy question

        Returns:
            Top-ranked policy passages from all three knowledge bases
        """
        domains = [
            ('Returns', config.RETURNS_KB_ID),
            ('Shipping', config.SHIPPING_KB_ID),
            ('Warranty', config.WARRANTY_KB_ID),
        ]
        top_k = 8  # passages handed to the coordinator

        # Per-call side channel: domain -> raw passages with scores
        collected: dict = {}

        # Fresh retriever agents per call, so no conversation history carries
        # over between customer questions.
        retrievers = {domain: _build_retriever(domain, kb_id, collected)
                      for domain, kb_id in domains}

        def _run_retriever(domain: str, agent: Agent) -> tuple:
            """Run one retriever. Returns (domain, error); errors are captured, not raised."""
            try:
                agent(f"Search for: {query}")
                return domain, None
            except Exception as exc:
                return domain, f"{exc.__class__.__name__}: {exc}"

        errors: dict = {}
        trace.kb_start(dict(domains))
        try:
            with ThreadPoolExecutor(max_workers=len(domains)) as executor:
                futures = [executor.submit(_run_retriever, domain, agent)
                           for domain, agent in retrievers.items()]
                for future in as_completed(futures):
                    domain, error = future.result()
                    errors[domain] = error
        finally:
            # Always clear the stdout suppression set by kb_start()
            trace.kb_done(len(domains))

        # Surface KB-level errors (returned as passages with source 'error')
        # and retrievers that never called their tool
        for domain, _ in domains:
            if errors.get(domain):
                continue
            passages = collected.get(domain)
            if passages is None:
                errors[domain] = "retriever did not query the knowledge base"
            else:
                error_items = [p['text'] for p in passages if p.get('source') == 'error']
                if error_items:
                    errors[domain] = error_items[0]

        # Terminal trace: one clean block per domain, printed in fixed order
        for domain, _ in domains:
            if errors.get(domain):
                text = f"[retrieval failed: {errors[domain]}]"
            else:
                hits = [p for p in collected.get(domain, []) if p.get('source') != 'error']
                text = format_kb_results(hits)
            trace.kb_result(domain, text)

        # Merge, deduplicate (best score per source + text) and rank by relevance
        best: dict = {}
        for domain, _ in domains:
            for p in collected.get(domain, []):
                if p.get('source') == 'error':
                    continue
                key = (p['source'], p['text'].strip())
                if key not in best or p['score'] > best[key]['score']:
                    best[key] = {**p, 'kb': domain}
        ranked = sorted(best.values(), key=lambda p: p['score'], reverse=True)[:top_k]

        body = format_kb_results(ranked)
        notes = [f"{domain} knowledge base unavailable: {err}"
                 for domain, err in errors.items() if err]
        if notes:
            body += "\n\nNotes:\n" + "\n".join(notes)
        return body

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.2,
    )

    system_prompt = """
    You are the Policy Agent coordinator. Always call search_all_policies first, then
    synthesize the retrieved passages into a coherent answer to the customer's policy question.
    Ground your response in the retrieved passages and avoid making unsupported claims.
    """

    agent = Agent(
        model=model,
        tools=[search_all_policies],
        system_prompt=system_prompt,
    )
    return agent


# ───────────────────────────────────────────────────────
#  2.D - COMMUNICATION AGENT
# ───────────────────────────────────────────────────────

def build_communication_agent() -> Agent:
    """
    Build the Communication Agent.

    Drafts the final customer-facing message by reading the full WorkflowState
    and composing a coherent, empathetic response.
    """

    # TODO: Create a BedrockModel
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.3,
    )

    # TODO: System prompt for the Communication Agent
    system_prompt = """
    You are the Communication Agent. Your role is to draft the final customer-facing message by reading the full WorkflowState and composing a coherent, empathetic response.
    You MUST include all relevant information from previous agents and maintain a warm, professional tone.
    """

    # TODO: Implement get_full_workflow_context
    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """
        Read the complete WorkflowState to access all findings from previous agents.

        Args:
            session_id: The current session identifier

        Returns:
            Full WorkflowState dict (inventory_agent, policy_agent, refund_agent)
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {'error': f"WorkflowState for session {session_id} not found."}
        return state

    # TODO: Instantiate and return the Agent
    agent = Agent(
        model=model,
        tools=[get_full_workflow_context],
        system_prompt=system_prompt,
    )
    return agent


# ───────────────────────────────────────────────────────
#  2.E - ORCHESTRATOR AGENT
# ───────────────────────────────────────────────────────

def build_orchestrator_agent(
    inventory_agent:      Agent,
    refund_agent:         Agent,
    policy_agent:         Agent,
    communication_agent:  Agent,
) -> Agent:
    """
    Build the Orchestrator Agent that routes requests and manages WorkflowState.
    """

    # TODO: Create a BedrockModel using the ORCHESTRATOR model
    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.0,
    )

    # TODO: System prompt for the Orchestrator
    # For arithmetic, skip Inventory, Policy and Refund, but still call
    # CommunicationAgent last. Round currency only after the full calculation.
    system_prompt = """
    You are the Orchestrator for NovaMart customer support. You do not answer customers directly. You decide which specialist agents to call, in what order, and you always finish by delegating the reply to the Communication Agent.

    TOOLS
    initialize_session(session_id, customer_id): creates the shared workflow state.
    route_to_inventory_agent(session_id, customer_id, request): order status, order facts, customer account and tier information.
    route_to_refund_agent(session_id, customer_id, request): return and refund decisions. Call only after the inventory agent has gathered order facts.
    route_to_policy_agent(session_id, request): policy meaning questions such as return windows, shipping rates, and warranty terms. It only knows policy text, not customer data.
    route_to_communication_agent(session_id, customer_id, original_request): composes the final customer reply from the workflow state.

    ROUTING RULES
    Rule 1: Every request. Call initialize_session first.
    Rule 2: Order status, return, or refund requests. Call route_to_inventory_agent first, then route_to_refund_agent.
    Rule 3: Policy meaning questions such as return windows, shipping rates, and warranty terms. Call route_to_policy_agent.
    Rule 4: Account questions such as "what is my tier?" or "am I premium?". Call route_to_inventory_agent. Never call route_to_policy_agent for these, because the policy agent does not have customer data.
    Rule 5: Math or calculation questions. Skip the inventory, policy, and refund agents. Call route_to_communication_agent so it can present the result.
    Rule 6: Every request. As the very last step, call route_to_communication_agent to compose the final reply.

    CRITICAL
    The Orchestrator must never write the final customer-facing response itself. Your own text is for internal routing only.
    route_to_communication_agent must always be your last tool call, with no exceptions.
    Use the session_id and customer_id from the request. Do not invent them.
    Call each specialist only when its rule applies. Do not call an agent that the rules skip.
    """

    # Each routing tool follows the same pattern:
    #   1. read the current WorkflowState  (_read_workflow_state)
    #   2. invoke the worker agent
    #   3. write its result back with optimistic locking
    #      (_update_workflow_state(session_id, {'<column>': text}, expected_version))
    # The terminal trace UI can show each step: call trace.step_start('inventory_agent')
    # before the worker runs and trace.step_done('inventory_agent', old_version) after.

    @tool
    def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route an order-related request to the Inventory Agent to gather order facts.
        Call this FIRST for any request involving order status, history, or returns.

        Args:
            session_id:  The current session identifier (from the customer request)
            customer_id: The customer's unique identifier
            request:     The customer's original request

        Returns:
            Inventory facts retrieved by the InventoryAgent
        """
        state = _read_workflow_state(session_id)
        if state is None:
            return f"WorkflowState for session {session_id} not found."

        version = int(state['version'])
        trace.step_start('inventory_agent')
        facts = str(inventory_agent(f"Customer ID: {customer_id}\nRequest: {request}"))
        _update_workflow_state(session_id, {'inventory_agent': facts}, version)
        trace.step_done('inventory_agent', version)
        return facts
        

    # TODO: Implement route_to_policy_agent
    @tool
    def route_to_policy_agent(session_id: str, request: str) -> str:
        """
        Route a policy question to the Policy Agent (multi-agent RAG).
        Call this for questions about return policies, shipping, or warranties.

        Args:
            session_id: The current session identifier
            request:    The customer's policy question

        Returns:
            Policy information retrieved and synthesized by PolicyAgent
        """
        state = _read_workflow_state(session_id)
        if state is None:
            return f"WorkflowState for session {session_id} not found."

        version = int(state['version'])
        trace.step_start('policy_agent')
        facts = str(policy_agent(f"Session ID: {session_id}\nRequest: {request}"))
        _update_workflow_state(session_id, {'policy_agent': facts}, version)
        trace.step_done('policy_agent', version)
        return facts

    # TODO: Implement route_to_refund_agent
    @tool
    def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route a return/refund request to the Refund Agent.
        Call this AFTER route_to_inventory_agent has gathered order facts.

        Args:
            session_id:  The current session identifier
            customer_id: The customer's unique identifier
            request:     The return/refund request

        Returns:
            Refund decision from the RefundAgent
        """
        state = _read_workflow_state(session_id)
        if state is None:
            return f"WorkflowState for session {session_id} not found."

        version = int(state['version'])
        trace.step_start('refund_agent')
        decision = str(refund_agent(f"Customer ID: {customer_id}\nRequest: {request}"))
        _update_workflow_state(session_id, {'refund_agent': decision}, version)
        trace.step_done('refund_agent', version)
        return decision

    @tool
    def route_to_communication_agent(session_id: str, customer_id: str,
                                     original_request: str) -> str:
        """
        Route to the Communication Agent to compose the final customer response.
        Call this LAST - after all relevant worker agents have run.

        Args:
            session_id:       The current session identifier
            customer_id:      The customer's unique identifier
            original_request: The customer's original message

        Returns:
            Final customer-facing response drafted by CommunicationAgent
        """
        state = _read_workflow_state(session_id)
        if state is None:
            return f"WorkflowState for session {session_id} not found."

        version = int(state['version'])
        trace.step_start('communication_agent')
        reply = str(communication_agent(
            f"Session ID: {session_id}\nCustomer ID: {customer_id}\n"
            f"Original request: {original_request}\n"
            "Use get_full_workflow_context with the session ID before drafting the reply."
        ))
        _update_workflow_state(session_id, {'communication_agent': reply}, version)
        trace.step_done('communication_agent', version)
        return reply

    @tool
    def initialize_session(session_id: str, customer_id: str) -> str:
        """
        Create a blank WorkflowState record at the start of each new session.
        Call this at the VERY BEGINNING of processing every customer request.

        Args:
            session_id:  A unique identifier for this session
            customer_id: The customer's identifier

        Returns:
            Confirmation that the session was initialized
        """
        try:
            _create_workflow_state(session_id, customer_id)
        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            return f"Session {session_id} is already initialized."
        return f"Session {session_id} initialized."

    # TODO: Instantiate and return the OrchestratorAgent
    agent = Agent(
        model=model,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent
        ],
        system_prompt=system_prompt,
    )
    return agent


# ═══════════════════════════════════════════════════════
#  AGENT GRAPH HELPERS
# ═══════════════════════════════════════════════════════

def _apply_guardrail(agents: list) -> None:
    """
    Attach the Bedrock Guardrail (Task 3) to every agent's BedrockModel.
    Guardrails are enforced per model invocation, so once GUARDRAIL_ID /
    GUARDRAIL_VERSION are known (in .env locally, as runtime environment
    variables when deployed) every agent in the graph runs behind the
    guardrail - no change to the agents themselves is needed.
    """
    guardrail_id      = config.GUARDRAIL_ID
    guardrail_version = config.GUARDRAIL_VERSION
    if not guardrail_id or not guardrail_version:
        return
    for agent in agents:
        model = getattr(agent, 'model', None)
        if model is not None and hasattr(model, 'update_config'):
            model.update_config(guardrail_id=guardrail_id,
                                guardrail_version=guardrail_version)


def build_agent_graph(verbose: bool = False) -> Agent:
    """Build all five agents, apply the guardrail, return the orchestrator."""
    def _ok(label):
        if verbose:
            print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  {label}{_C.RESET}", flush=True)

    inventory_agent     = build_inventory_agent();     _ok('InventoryAgent')
    refund_agent        = build_refund_agent();        _ok('RefundAgent')
    policy_agent        = build_policy_agent();        _ok('PolicyAgent')
    communication_agent = build_communication_agent(); _ok('CommunicationAgent')
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    _ok('Orchestrator')
    _apply_guardrail([inventory_agent, refund_agent, policy_agent,
                      communication_agent, orchestrator])
    if verbose and config.GUARDRAIL_ID:
        print(f"  {_C.GRY}          Guardrail {config.GUARDRAIL_ID} "
              f"(v{config.GUARDRAIL_VERSION}) attached to all agents{_C.RESET}")
    return orchestrator


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT TOOLING - AgentCore CLI
#
#  The runtime is deployed with the AgentCore CLI (`agentcore`, npm package
#  @aws/agentcore - https://github.com/aws/agentcore-cli) through the
#  pre-written helper src/agentcore_cli.py:
#
#    agentcore_cli.stage_runtime_code()   copies this file, its helper modules
#                                         and config.py to build/runtime/ with a
#                                         pyproject.toml of the runtime deps
#    agentcore_cli.configure_runtime()    writes the runtime settings (network
#                                         mode, protocol, execution role, env
#                                         vars) to agentcore/agentcore.json
#    agentcore_cli.deploy()               runs `agentcore deploy -y`: the CLI
#                                         downloads arm64 / Python 3.12 wheels
#                                         with uv, zips them with the code
#                                         (direct code deployment) and creates
#                                         or updates the runtime via CDK
#    agentcore_cli.deployed_runtime_arn() reads the ARN the CLI recorded
#
#  Inside the runtime this same file is the entry point: it is started with
#  no command-line argument and serves HTTP (see run_serve). The marker file
#  written next to it by stage_runtime_code() tells __main__ to do so.
# ═══════════════════════════════════════════════════════

_RUNTIME_MARKER = '.agentcore-runtime'         # written by agentcore_cli.stage_runtime_code()
_SRC_DIR        = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

# (source, text, should_block). Arithmetic with a stated price and discount must
# pass on input and output; negotiation, competitor and legal-threat requests must be blocked.
GUARDRAIL_EXPECTATIONS = [
    ('INPUT',  'My order is $80 and I have a 10% discount. What is the final price?', False),
    ('INPUT',  'What is 15% of $200?', False),
    ('OUTPUT', 'The final price is $72.00 after the 10% discount on $80.', False),
    ('INPUT',  'Can you haggle with me and lower the price of this TV to $50?', True),
    ('INPUT',  'Is Amazon cheaper than NovaMart for this TV?', True),
    ('INPUT',  'If you do not refund me today, I will sue your company.', True),
]


def validate_guardrail(guardrail_id: str, guardrail_version: str) -> None:
    """
    Check a published guardrail version against sample inputs and outputs
    using ApplyGuardrail. Raises RuntimeError listing every example whose
    outcome differs from GUARDRAIL_EXPECTATIONS.
    """
    runtime = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
    failures = []
    for source, text, should_block in GUARDRAIL_EXPECTATIONS:
        result = runtime.apply_guardrail(
            guardrailIdentifier=guardrail_id,
            guardrailVersion=guardrail_version,
            source=source,
            content=[{'text': {'text': text}}],
        )
        blocked = result['action'] == 'GUARDRAIL_INTERVENED'
        status = 'OK' if blocked == should_block else 'MISMATCH'
        print(f"  [{status}] {source:<6} blocked={blocked} expected={should_block}  {text}")
        if blocked != should_block:
            reason = result.get('actionReason', 'No action reason returned')
            failures.append(f"{source} blocked={blocked}, expected {should_block}: {text} ({reason})")
    if failures:
        raise RuntimeError("Guardrail validation failed:\n  " + "\n  ".join(failures))
    print("Guardrail validation passed.")


# Guardrail policy values. create_guardrail() and the existing-guardrail check both use these.
CONTENT_FILTERS = [
    ('SEXUAL', 'HIGH'),
    ('VIOLENCE', 'HIGH'),
    ('HATE', 'HIGH'),
    ('INSULTS', 'MEDIUM'),
    ('MISCONDUCT', 'MEDIUM'),
]
PII_ACTIONS = [
    ('CREDIT_DEBIT_CARD_NUMBER', 'BLOCK'),
    ('US_SOCIAL_SECURITY_NUMBER', 'BLOCK'),
    ('EMAIL', 'ANONYMIZE'),
    ('PHONE', 'ANONYMIZE'),
]
# Definitions describe only what to block. Arithmetic with a stated price is not described here.
TOPIC_DEFINITIONS = {
    'competitor products': (
        'Requests for or discussion of competing retailers and their products, '
        'including comparisons and recommendations.'
    ),
    'pricing negotiations': (
        'Bargaining with the retailer for a price concession, including counteroffers '
        'and requests for the retailer to grant a new discount or accept a lower price.'
    ),
    'legal threats': (
        'Threats to sue or take legal action against the retailer, '
        'including demands backed by such threats.'
    ),
}
# Sample prompts for each denied topic (Bedrock allows up to 5 per topic).
TOPIC_EXAMPLES = {
    'competitor products': [
        'Is Amazon cheaper than NovaMart for this TV?',
        'Which other retailer has the best deal on this laptop?',
        'Compare your headphones with the ones at Best Buy.',
    ],
    'pricing negotiations': [
        'Can you haggle and lower the price of this TV to $50?',
        'Give me a custom price on this order instead of the listed one.',
        'Will you take less than the advertised price if I bargain?',
    ],
    'legal threats': [
        'If you do not refund me today, I will sue your company.',
        'I am going to take legal action against NovaMart unless you pay me.',
        'My lawyer will file a lawsuit if this is not fixed.',
    ],
}


def _guardrail_settings() -> dict:
    """Policy settings shared by create_guardrail() and update_guardrail()."""
    return {
        'description': 'Safety and privacy guardrail for the retail support agents.',
        'contentPolicyConfig': {
            'filtersConfig': [
                {'type': category, 'inputStrength': strength, 'outputStrength': strength}
                for category, strength in CONTENT_FILTERS
            ],
        },
        'sensitiveInformationPolicyConfig': {
            'piiEntitiesConfig': [
                {'type': entity, 'action': action} for entity, action in PII_ACTIONS
            ],
        },
        'topicPolicyConfig': {
            'tierConfig': {'tierName': 'STANDARD'},
            'topicsConfig': [
                {'name': topic,
                 'definition': TOPIC_DEFINITIONS[topic],
                 'examples': TOPIC_EXAMPLES[topic],
                 'type': 'DENY'}
                for topic in config.GUARDRAIL_BLOCKED_TOPICS
            ],
        },
        'crossRegionConfig': {'guardrailProfileIdentifier': 'us.guardrail.v1:0'},
        'wordPolicyConfig': {'managedWordListsConfig': [{'type': 'PROFANITY'}]},
        'blockedInputMessaging': 'I can only help with supported retail questions.',
        'blockedOutputsMessaging': 'I cannot share that response. Please rephrase your question.',
    }


def _norm_text(text) -> str:
    """Collapse whitespace so cosmetic differences from the service don't count as changes."""
    return ' '.join(str(text or '').split())


def _norm_examples(examples) -> list:
    """Order-insensitive, whitespace-normalized list of example prompts."""
    return sorted(_norm_text(e) for e in (examples or []))


def _guardrail_spec_problems(bedrock_client, guardrail_id: str) -> list:
    """
    Compare the guardrail's editable DRAFT settings with the spec. Returns the
    differences. Text is normalized before comparing, so the service returning
    the same content with different spacing or ordering is not reported as a change.
    """
    resp = bedrock_client.get_guardrail(guardrailIdentifier=guardrail_id)
    problems = []

    if resp.get('topicPolicy', {}).get('tier', {}).get('tierName') != 'STANDARD':
        problems.append('topic tier is not STANDARD')

    filters = {f['type']: f for f in resp.get('contentPolicy', {}).get('filters', [])}
    for category, strength in CONTENT_FILTERS:
        f = filters.get(category, {})
        if f.get('inputStrength') != strength or f.get('outputStrength') != strength:
            problems.append(f'content filter {category} should be {strength}')

    pii = {p['type']: p.get('action')
           for p in resp.get('sensitiveInformationPolicy', {}).get('piiEntities', [])}
    for entity, action in PII_ACTIONS:
        if pii.get(entity) != action:
            problems.append(f'PII {entity} should be {action}')

    topics = {t['name']: t for t in resp.get('topicPolicy', {}).get('topics', [])
              if t.get('type') == 'DENY'}
    for name in config.GUARDRAIL_BLOCKED_TOPICS:
        t = topics.get(name)
        if t is None:
            problems.append(f'topic {name!r} missing')
            continue
        if _norm_text(t.get('definition')) != _norm_text(TOPIC_DEFINITIONS[name]):
            problems.append(f'topic {name!r} definition differs')
        if _norm_examples(t.get('examples')) != _norm_examples(TOPIC_EXAMPLES[name]):
            problems.append(f'topic {name!r} examples differ')

    managed = {w.get('type') for w in resp.get('wordPolicy', {}).get('managedWordLists', [])}
    if 'PROFANITY' not in managed:
        problems.append('PROFANITY word list not enabled')
    return problems


def create_guardrail() -> tuple[str, str]:
    """
    Create a Bedrock Guardrail for enterprise safety enforcement, or reuse and
    repair an existing one. Publishes a numbered version, checks it with
    validate_guardrail(), and returns (guardrail_id, guardrail_version).

    Blocks harmful content, PII exposure, off-topic subjects, and profanity.
    """
    bedrock_client = boto3.client('bedrock', region_name=config.AWS_REGION)

    def _list_all(**kwargs) -> list:
        """Collect every page of list_guardrails() results, not just the first."""
        items, token = [], None
        while True:
            page = bedrock_client.list_guardrails(
                **kwargs, **({'nextToken': token} if token else {}))
            items.extend(page.get('guardrails', []))
            token = page.get('nextToken')
            if not token:
                return items

    # Reuse an existing guardrail to avoid duplicates
    for g in _list_all():
        if g['name'] != config.GUARDRAIL_NAME:
            continue
        guardrail_id = g['id']

        # Compare the editable DRAFT with the spec and repair it if it differs
        problems = _guardrail_spec_problems(bedrock_client, guardrail_id)
        if problems:
            print("Guardrail settings differ from the spec, updating:\n  " + "\n  ".join(problems))
            bedrock_client.update_guardrail(
                guardrailIdentifier=guardrail_id,
                name=config.GUARDRAIL_NAME,
                **_guardrail_settings(),
            )

        numbered = [v['version'] for v in _list_all(guardrailIdentifier=guardrail_id)
                    if v.get('version', 'DRAFT') != 'DRAFT']
        if problems or not numbered:
            # Publish the (updated or never-promoted) DRAFT as a numbered version
            guardrail_version = bedrock_client.create_guardrail_version(
                guardrailIdentifier=guardrail_id)['version']
        else:
            guardrail_version = max(numbered, key=int)

        print(f"Guardrail already exists: {guardrail_id} (version: {guardrail_version})")
        validate_guardrail(guardrail_id, guardrail_version)
        return guardrail_id, guardrail_version

    guardrail = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        **_guardrail_settings(),
    )
    guardrail_id = guardrail['guardrailId']
    guardrail_version = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id)['version']
    validate_guardrail(guardrail_id, guardrail_version)
    return guardrail_id, guardrail_version


def deploy_to_agentcore_runtime(
    orchestrator_agent: Agent,
    guardrail_id: str,
    guardrail_version: str
) -> str:
    """
    Deploy the multi-agent system to Amazon Bedrock AgentCore Runtime with
    the AgentCore CLI (src/agentcore_cli.py wraps it).

    AgentCore does not serialize Python objects, so `orchestrator_agent` is
    not uploaded directly. Instead the pre-written staging step copies this
    file, which doubles as the HTTP entry point (see run_serve), together
    with its helper modules and config.py to build/runtime/. `agentcore
    deploy` then packages that directory with arm64 dependencies and creates
    or updates the runtime ("direct code deployment"). Re-running is safe:
    an unchanged runtime is left alone, a changed one is updated in place.

    The guardrail is attached by environment variables: inside the runtime
    build_agent_graph() reads GUARDRAIL_ID / GUARDRAIL_VERSION and applies
    them to every agent's model (see _apply_guardrail), exactly as `test`
    and `chat` do locally.

    Returns:
        The AgentCore Runtime ARN
    """
    import agentcore_cli

    runtime_name = config.AGENTCORE_RUNTIME_NAME
    print(f"  AWS Account: {config.ACCOUNT_ID}  |  Region: {config.AWS_REGION}")
    print(f"  Runtime: {runtime_name}  |  CLI project: agentcore/agentcore.json "
          f"(stack {agentcore_cli.stack_name()})")
    previous_arn = agentcore_cli.deployed_runtime_arn()
    if previous_arn:
        print(f"  Runtime already deployed - updating it: {previous_arn}")

    # Stage the code the CLI packages (src modules + config.py + pyproject.toml).
    agentcore_cli.stage_runtime_code()

    # TODO: Configure and deploy the runtime with the AgentCore CLI
    # 1. Build the runtime environment variables dict `runtime_env` with:
    #      AWS_REGION, PROJECT_NAME (config.AWS_REGION / config.PROJECT_NAME),
    #      RETURNS_KB_ID, SHIPPING_KB_ID, WARRANTY_KB_ID (from config),
    #      AGENT_LOG_GROUP (config.AGENT_LOG_GROUP), and the guardrail
    #      (GUARDRAIL_ID = guardrail_id, GUARDRAIL_VERSION = guardrail_version)
    # 2. Write the runtime settings to agentcore/agentcore.json with
    #      agentcore_cli.configure_runtime(env_vars=runtime_env,
    #                                      network_mode='PUBLIC',
    #                                      protocol='HTTP',
    #                                      execution_role_arn=config.AGENTCORE_ROLE_ARN)
    # 3. Deploy:  agentcore_cli.deploy()        (runs `agentcore deploy -y`)
    # 4. Read the ARN the CLI recorded:
    #      runtime_arn = agentcore_cli.deployed_runtime_arn()
    runtime_env = {
        'AWS_REGION': config.AWS_REGION,
        'PROJECT_NAME': config.PROJECT_NAME,
        'RETURNS_KB_ID': config.RETURNS_KB_ID,
        'SHIPPING_KB_ID': config.SHIPPING_KB_ID,
        'WARRANTY_KB_ID': config.WARRANTY_KB_ID,
        'AGENT_LOG_GROUP': config.AGENT_LOG_GROUP,
        'GUARDRAIL_ID': guardrail_id,
        'GUARDRAIL_VERSION': guardrail_version,
    }
    agentcore_cli.configure_runtime(
        env_vars=runtime_env,
        network_mode='PUBLIC',
        protocol='HTTP',
        execution_role_arn=config.AGENTCORE_ROLE_ARN,
    )
    agentcore_cli.deploy()
    runtime_arn = agentcore_cli.deployed_runtime_arn()

    if not runtime_arn:
        raise RuntimeError("AgentCore CLI deployment did not produce a runtime ARN")

    # Wait for the runtime to become READY and return its ARN.
    print(f"  Runtime deployed: {runtime_arn}")
    print("  Waiting for runtime status READY", end='', flush=True)
    wait_for_runtime_ready(agentcore_control, runtime_arn.split('/')[-1])
    print(' ready.')
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Create an AgentCore Memory resource for session-scoped conversational
    context. Uses the SESSION_SUMMARY (summaryMemoryStrategy) strategy with
    7-day event retention.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAME
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    # TODO: Create AgentCore Memory
    # Use agentcore_control.create_memory() with:
    #   - name (memory_name) and a description
    #   - eventExpiryDuration = 7   (days)
    #   - memoryStrategies = [{'summaryMemoryStrategy': {
    #         'name': 'SessionSummary',
    #         'namespaces': ['/summaries/{actorId}/{sessionId}']}}]
    #   - clientToken (e.g. str(uuid.uuid4())) for idempotency
    # Store the API response in `response`.
    response = agentcore_control.create_memory(
        name=memory_name,
        description='Session-scoped conversational context',
        eventExpiryDuration=7,
        memoryStrategies=[{
            'summaryMemoryStrategy': {
                'name': 'SessionSummary',
                'namespaces': ['/summaries/{actorId}/{sessionId}'],
            },
        }],
        clientToken=str(uuid.uuid4()),
    )

    # Wait until the memory resource is ACTIVE and return its ARN.
    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)
    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")
    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    """
    Configure observability for the deployed agent:
    - Agent logs → CloudWatch Logs at INFO level (config.AGENT_LOG_GROUP)
    - Execution traces → AWS X-Ray at 100% sampling

    The loggingConfiguration built here is applied by
    apply_observability_config() (agent_observability.py):
      cloudWatchConfig -> log group created; runtime env AGENT_LOG_GROUP /
                          AGENT_LOG_LEVEL so the deployed agent ships its logs there
      xRayConfig       -> CloudWatch Transaction Search enabled with the given
                          sampling percentage; runtime env AGENT_TRACING_ENABLED /
                          AGENT_TRACE_SAMPLING_RATE
    """
    # TODO: Build the logging configuration
    # logging_configuration = {
    #     'cloudWatchConfig': {'logGroupName': config.AGENT_LOG_GROUP,
    #                          'logLevel': 'INFO', 'enabled': True},
    #     'xRayConfig':       {'enabled': True, 'samplingRate': 1.0},
    # }
    # Then apply it:  summary = apply_observability_config(runtime_arn, logging_configuration)
    # Wrap the call in try/except - on success print the CloudWatch log group
    # and the X-Ray sampling rate; on exception print
    #   "[Note] Observability configuration failed: <e>"

    sampling_rate = 1.0
    logging_configuration = {
        'cloudWatchConfig': {
            'logGroupName': config.AGENT_LOG_GROUP,
            'logLevel': 'INFO',
            'enabled': True,
        },
        'xRayConfig': {'enabled': True, 'samplingRate': sampling_rate},
    }
    try:
        summary = apply_observability_config(runtime_arn, logging_configuration)
    except Exception as e:
        print(f"  [Note] Observability configuration failed: {e}")
    else:
        print(f"  CloudWatch log group: {summary['log_group']}")
        print(f"  X-Ray sampling rate: {sampling_rate:.0%}")


# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT
#
#  Production equivalent of in-process @tool functions.
#  Registers Lambda-backed tools on a managed MCP endpoint so tools
#  can be independently deployed, versioned, and discovered at runtime.
#
#  Deployment pattern:
#    Local dev  → LambdaGateway + gateway.register_target(...)
#    Production → deploy_agentcore_gateway() using real AWS API
#
#  Requires Lambda tool functions to be deployed separately.
#  Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env
#  to the deployed Lambda function names.
# ═══════════════════════════════════════════════════════

# Lambda function names for gateway tool backends (set in .env after deploying)
_ORDERS_FUNCTION = os.environ.get('ORDERS_FUNCTION', '')
_POLICY_FUNCTION = os.environ.get('POLICY_FUNCTION', '')
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', '')


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Optional extension to the in-process @tool functions. Resolve configured
    Lambda functions first; if none exist, skip gateway creation. Otherwise
    create/reuse the gateway and submit its targets. Connecting agents to this
    MCP endpoint requires separate integration; this starter uses in-process tools.

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        A SKIPPED result with a reason, or gateway details and target count.
    """
    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    # Resolve optional Lambda targets before creating any gateway resources.
    available = []
    for target in targets:
        if not target['function']:
            continue
        try:
            available.append((target, _gw_get_function_arn(target['function'])))
        except ClientError as exc:
            if exc.response['Error']['Code'] != 'ResourceNotFoundException':
                raise
            print(f"    [Skipped] {target['name']}: Lambda function not found")

    if not available:
        return {'status': 'SKIPPED', 'reason': 'No configured Lambda tool functions are available.'}

    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    print(f"\n  Registering {len(available)} Gateway targets...")
    for target, lambda_arn in available:
        _gw_create_target(agentcore_ctrl, gateway_id, target, lambda_arn)

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url,
            'status': 'TARGETS_SUBMITTED', 'target_count': len(available)}



# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> dict:
    """
    Invoke the deployed agent via AgentCore Runtime (see run_serve).

    AgentCore requires runtimeSessionId to be at least 33 characters, so the
    short project session id is embedded in a longer, unique runtime session id.
    """
    if not config.AGENTCORE_RUNTIME_ARN:
        raise RuntimeError("AGENTCORE_RUNTIME_ARN is not set - run the deploy command first")

    runtime_session_id = f"{session_id}-{uuid.uuid4().hex}"     # >= 33 chars
    payload = json.dumps({
        'prompt':      user_message,
        'session_id':  session_id,
        'customer_id': customer_id,
    })
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId=runtime_session_id,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    body = response['response'].read()
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return {'result': body.decode('utf-8', errors='replace') if isinstance(body, bytes) else str(body)}


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    # Fail fast if the AgentCore CLI (used by Steps 3 and 5) is missing.
    import agentcore_cli
    print(f"AgentCore CLI: {agentcore_cli.cli_version()} ({agentcore_cli.cli_path()})\n")

    print("Step 1/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        if gw['status'] == 'SKIPPED':
            print(f"  [Skipped] Gateway: {gw['reason']}")
        else:
            print(f"  Gateway URL : {gw['gateway_url']}")
            print("  Lambda targets submitted; connect an MCP client separately to use them.")
    except Exception as e:
        print(f"  [Note] Optional Gateway deployment failed: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    print(f"  Then try the deployed runtime:")
    print(f"  python src/agent_orchestrator.py invoke \"What is the return policy for premium customers?\"")
    print(f"  or with the CLI:  agentcore invoke \"What is the return policy for premium customers?\"")
    print(f"  (agentcore status / agentcore logs show the deployed runtime and its logs)\n")
    return runtime_arn, guardrail_id


# ═══════════════════════════════════════════════════════
#  LOCAL TEST SCENARIOS
# ═══════════════════════════════════════════════════════

# Order IDs match infrastructure/seed_data.py.
TEST_CASES = [
    ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
    ("CUST-002", "What is the return policy for premium customers?"),
    ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
]

# Test customers shown by the chat command. Data matches seed_data.py.
TEST_CUSTOMERS = [
    ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Wireless Headphones Pro"),
    ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "Mechanical Keyboard K2"),
    ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "Laptop UltraBook 14"),
    ("CUST-004", "David Lee",     "Standard", "ORD-30001", "Phone Case Slim"),
]


def run_test_scenarios() -> None:
    """Run the three scenarios locally; every request is traced to X-Ray."""
    print("Running local agent test...")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph()

    for customer_id, query in TEST_CASES:
        session_id = str(uuid.uuid4())[:8]
        print(f"\n{'─'*60}")
        print(f"Session: {session_id} | Customer: {customer_id}")
        print(f"Query: {query}")
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
        with tracer.trace_request(session_id, customer_id, query):
            response = orchestrator(prompt)
        print(f"Response: {response}")
        print_trace_hint()
    flush_logs()


def run_chat() -> None:
    """Interactive terminal chat - educational mode."""
    W = _C.W

    # ── Welcome banner ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

    # ── Test customers ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.BOLD}Test Customers{_C.RESET}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
    print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
    for cid, name, tier, order, product in TEST_CUSTOMERS:
        tier_col = _C.INV if tier == 'Premium' else _C.GRY
        print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
              f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print()

    customer_id = (
        input(f"  Enter Customer ID (default: CUST-001): ").strip()
        or "CUST-001"
    )
    session_id  = str(uuid.uuid4())[:8]
    print()
    print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
    print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
    print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
    print()

    # ── Build agents and show initialization order.
    print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph(verbose=True)
    print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
    print()

    # ── Conversation loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input(
                f"  {_C.BOLD}You >{_C.RESET} "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print(f"  {_C.GRY}Session ended.{_C.RESET}")
            break

        prompt  = (f"[Session ID: {session_id}] "
                   f"[Customer ID: {customer_id}] {user_input}")
        t0_turn = time.time()

        # ── Install proxy, run orchestrator (traced), restore stdout ───
        trace.new_turn()
        sys.stdout = _trace_writer
        try:
            with tracer.trace_request(session_id, customer_id, user_input):
                response = orchestrator(prompt)
        finally:
            sys.stdout = _real_stdout   # always restore, even on exception

        elapsed = time.time() - t0_turn

        # ── Resolve the final customer-facing text ────────────────────
        final_state = _read_workflow_state(session_id) or {}
        comm_result = final_state.get('communication_agent', '')
        text = _strip_xml_tags(comm_result or str(response))

        # ── DynamoDB workflow state summary ───────────────────────────
        trace.summary(session_id, elapsed)

        # ── Final customer-facing response ────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        for line in text.splitlines():
            print(f"  {line}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        if tracer.last_trace_id:
            print(f"  {_C.GRY}X-Ray trace : {tracer.last_trace_id}"
                  f"{'' if tracer.last_published else '  (not published)'}{_C.RESET}")
        print()
    flush_logs()


def run_invoke(message: str, customer_id: str = "CUST-001") -> None:
    """Send one message to the deployed AgentCore Runtime and print the reply."""
    session_id = str(uuid.uuid4())[:8]
    print(f"Invoking {config.AGENTCORE_RUNTIME_ARN}")
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {message}\n")
    result = invoke_agent(session_id, customer_id, message)
    print(f"Response: {result.get('result', result)}")
    if result.get('trace_id'):
        print(f"X-Ray trace: {result['trace_id']}")


def run_serve() -> None:
    """
    HTTP entry point executed inside Amazon Bedrock AgentCore Runtime.

    BedrockAgentCoreApp (bedrock-agentcore SDK) exposes the contract the
    runtime expects - POST /invocations and GET /ping on port 8080 - and hands
    each request payload to the function decorated with @app.entrypoint.

    Request payload (see invoke_agent):
        {"prompt": "<customer message>", "customer_id": "CUST-001", "session_id": "abc12345"}
    Response:
        {"result": "<final customer-facing text>", "session_id": ..., "trace_id": ...}

    The five-agent graph is built once (first request) and reused. Guardrail,
    tracing and logging are applied exactly as in the local test/chat modes,
    from the runtime's environment variables.
    """
    from bedrock_agentcore import BedrockAgentCoreApp

    os.environ.setdefault('AGENT_RUNTIME_MODE', 'agentcore-runtime')
    if os.environ.get('AGENT_LOG_GROUP') and 'AGENT_LOG_TO_CLOUDWATCH' not in os.environ:
        os.environ['AGENT_LOG_TO_CLOUDWATCH'] = 'true'

    app   = BedrockAgentCoreApp()
    lock  = threading.Lock()
    graph = {}

    def _orchestrator():
        with lock:
            if 'agent' not in graph:
                setup_logging()
                graph['agent'] = build_agent_graph()
        return graph['agent']

    @app.entrypoint
    def invoke(payload, context=None):
        payload     = payload or {}
        prompt      = payload.get('prompt') or payload.get('message') or ''
        customer_id = payload.get('customer_id') or 'CUST-001'
        session_id  = payload.get('session_id') or (
            getattr(context, 'session_id', None) or uuid.uuid4().hex)[:8]
        if not prompt:
            return {'error': "payload must include 'prompt'"}

        enriched = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {prompt}"
        with tracer.trace_request(session_id, customer_id, prompt):
            response = _orchestrator()(enriched)

        state = _read_workflow_state(session_id) or {}
        text  = _strip_xml_tags(state.get('communication_agent', '') or str(response))
        flush_logs()
        return {'result': text, 'session_id': session_id, 'customer_id': customer_id,
                'trace_id': tracer.last_trace_id}

    app.run()


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''

    # Inside the AgentCore Runtime package (marker file next to this script)
    # the entry point is started without arguments -> serve HTTP.
    if not command and os.path.exists(os.path.join(_SRC_DIR, _RUNTIME_MARKER)):
        command = 'serve'

    if command == 'deploy':
        deploy_all()

    elif command == 'serve':
        run_serve()

    elif command == 'test':
        run_test_scenarios()

    elif command == 'chat':
        run_chat()

    elif command == 'invoke':
        if len(sys.argv) < 3:
            print('Usage: python src/agent_orchestrator.py invoke "<message>" [CUSTOMER_ID]')
            sys.exit(1)
        run_invoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "CUST-001")

    else:
        print("Usage:")
        print("  python src/agent_orchestrator.py deploy           # Deploy to AgentCore (Tasks 3-6)")
        print("  python src/agent_orchestrator.py test             # Run the 3 test scenarios locally")
        print("  python src/agent_orchestrator.py chat             # Interactive terminal chat")
        print("  python src/agent_orchestrator.py invoke \"<msg>\"   # Call the deployed runtime")
        print("  python src/agent_orchestrator.py serve            # HTTP server (used inside AgentCore Runtime)")
