#!/usr/bin/env python3
"""
Bedrock Model Invoker Module

This module provides a flexible interface for invoking various AWS Bedrock-hosted models,
including Amazon Nova, Anthropic Claude, Mistral, and other model families.

Supports both standard and reasoning models with appropriate parameter configurations.
"""

import json
import logging
from typing import Dict, List, Optional, Any, Union
from enum import Enum

try:
    import boto3
    from botocore.exceptions import ClientError
except ImportError:
    raise ImportError("boto3 is required. Install it with: pip install boto3")


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelFamily(Enum):
    """Enum for supported Bedrock model families."""
    NOVA = "nova"
    CLAUDE = "claude"
    MISTRAL = "mistral"
    LLAMA = "llama"
    TITAN = "titan"
    COHERE = "cohere"
    AI21 = "ai21"


class ModelType(Enum):
    """Enum for model types (standard vs reasoning)."""
    STANDARD = "standard"
    REASONING = "reasoning"


class BedrockModelConfig:
    """
    Configuration class for Bedrock model parameters.
    
    Attributes:
        model_id: The Bedrock model ID (e.g., 'us.amazon.nova-pro-v1:0')
        model_family: The model family (Nova, Claude, Mistral, etc.)
        model_type: Whether it's a standard or reasoning model
        max_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature (0.0-1.0)
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter (for applicable models)
        stop_sequences: List of sequences that stop generation
        reasoning_config: Additional config for reasoning models
    """
    
    def __init__(
        self,
        model_id: str,
        model_family: ModelFamily,
        model_type: ModelType = ModelType.STANDARD,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        reasoning_config: Optional[Dict[str, Any]] = None
    ):
        self.model_id = model_id
        self.model_family = model_family
        self.model_type = model_type
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.stop_sequences = stop_sequences or []
        self.reasoning_config = reasoning_config or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary format."""
        config = {
            'model_id': self.model_id,
            'model_family': self.model_family.value,
            'model_type': self.model_type.value,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'top_p': self.top_p
        }
        if self.top_k is not None:
            config['top_k'] = self.top_k
        if self.stop_sequences:
            config['stop_sequences'] = self.stop_sequences
        if self.reasoning_config:
            config['reasoning_config'] = self.reasoning_config
        return config


class BedrockModelInvoker:
    """
    Main class for invoking AWS Bedrock models with support for multiple model families.
    
    This class handles the complexity of different model APIs and parameter formats,
    providing a unified interface for model invocation.
    """
    
    def __init__(self, region_name: str = "us-east-1", profile_name: Optional[str] = None):
        """
        Initialize the Bedrock client.
        
        Args:
            region_name: AWS region where Bedrock is available
            profile_name: Optional AWS profile name for credentials
        """
        session_params = {'region_name': region_name}
        if profile_name:
            session_params['profile_name'] = profile_name
            
        session = boto3.Session(**session_params)
        self.bedrock_runtime = session.client('bedrock-runtime')
        self.region_name = region_name
        logger.info(f"Initialized Bedrock client in region: {region_name}")
    
    def invoke_model(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Invoke a Bedrock model with the given configuration and messages.
        
        Args:
            config: Model configuration object
            messages: List of message dictionaries with 'role' and 'content' keys
            system_prompt: Optional system prompt for models that support it
            
        Returns:
            Dictionary containing the model response and metadata
            
        Raises:
            ValueError: If unsupported model family or invalid parameters
            ClientError: If AWS API call fails
        """
        try:
            # Build the request body based on model family
            if config.model_family == ModelFamily.NOVA:
                body = self._build_nova_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.CLAUDE:
                body = self._build_claude_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.MISTRAL:
                body = self._build_mistral_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.LLAMA:
                body = self._build_llama_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.TITAN:
                body = self._build_titan_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.COHERE:
                body = self._build_cohere_request(config, messages, system_prompt)
            elif config.model_family == ModelFamily.AI21:
                body = self._build_ai21_request(config, messages, system_prompt)
            else:
                raise ValueError(f"Unsupported model family: {config.model_family}")
            
            # Log the request (truncate for readability)
            logger.debug(f"Invoking model {config.model_id}")
            logger.debug(f"Request body: {json.dumps(body)[:500]}...")
            
            # Invoke the model
            response = self.bedrock_runtime.invoke_model(
                modelId=config.model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            # Parse the response
            response_body = json.loads(response['body'].read())
            
            # Extract the generated text based on model family
            result = self._parse_response(config.model_family, response_body)
            
            logger.info(f"Successfully invoked {config.model_id}")
            return result
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            logger.error(f"AWS API Error ({error_code}): {error_message}")
            raise
        except Exception as e:
            logger.error(f"Error invoking model: {str(e)}")
            raise
    
    def _build_nova_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Amazon Nova models."""
        body = {
            "messages": messages,
            "inferenceConfig": {
                "max_new_tokens": config.max_tokens,
                "temperature": config.temperature,
                "top_p": config.top_p,
            }
        }
        
        if system_prompt:
            body["system"] = [{"text": system_prompt}]
        
        if config.stop_sequences:
            body["inferenceConfig"]["stopSequences"] = config.stop_sequences
        
        # Add reasoning-specific parameters for Nova reasoning models
        if config.model_type == ModelType.REASONING:
            reasoning_params = config.reasoning_config
            if "max_reasoning_tokens" in reasoning_params:
                body["inferenceConfig"]["max_reasoning_tokens"] = reasoning_params["max_reasoning_tokens"]
            if "thinking_budget" in reasoning_params:
                body["thinkingConfig"] = {
                    "thinkingBudget": reasoning_params["thinking_budget"]
                }
        
        return body
    
    def _build_claude_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Anthropic Claude models."""
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": messages,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        
        if system_prompt:
            body["system"] = system_prompt
        
        if config.stop_sequences:
            body["stop_sequences"] = config.stop_sequences
        
        if config.top_k is not None:
            body["top_k"] = config.top_k
        
        return body
    
    def _build_mistral_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Mistral models."""
        # Mistral uses a similar format to Claude but with some differences
        body = {
            "prompt": self._format_messages_as_prompt(messages, system_prompt),
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        
        if config.top_k is not None:
            body["top_k"] = config.top_k
        
        if config.stop_sequences:
            body["stop"] = config.stop_sequences
        
        return body
    
    def _build_llama_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Meta Llama models."""
        body = {
            "prompt": self._format_messages_as_prompt(messages, system_prompt, format_type="llama"),
            "max_gen_len": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        
        return body
    
    def _build_titan_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Amazon Titan models."""
        prompt = self._format_messages_as_prompt(messages, system_prompt)
        
        body = {
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": config.max_tokens,
                "temperature": config.temperature,
                "topP": config.top_p,
            }
        }
        
        if config.stop_sequences:
            body["textGenerationConfig"]["stopSequences"] = config.stop_sequences
        
        return body
    
    def _build_cohere_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for Cohere models."""
        body = {
            "prompt": self._format_messages_as_prompt(messages, system_prompt),
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "p": config.top_p,
        }
        
        if config.stop_sequences:
            body["stop_sequences"] = config.stop_sequences
        
        return body
    
    def _build_ai21_request(
        self,
        config: BedrockModelConfig,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str]
    ) -> Dict[str, Any]:
        """Build request body for AI21 models."""
        body = {
            "prompt": self._format_messages_as_prompt(messages, system_prompt),
            "maxTokens": config.max_tokens,
            "temperature": config.temperature,
            "topP": config.top_p,
        }
        
        if config.stop_sequences:
            body["stopSequences"] = config.stop_sequences
        
        return body
    
    def _format_messages_as_prompt(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        format_type: str = "default"
    ) -> str:
        """
        Format messages as a single prompt string for models that don't support message APIs.
        
        Args:
            messages: List of message dictionaries
            system_prompt: Optional system prompt
            format_type: Format type ('default', 'llama', etc.)
        """
        prompt_parts = []
        
        if system_prompt:
            if format_type == "llama":
                prompt_parts.append(f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n")
            else:
                prompt_parts.append(f"System: {system_prompt}\n\n")
        
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            
            if format_type == "llama":
                if role == "user":
                    prompt_parts.append(f"{content} [/INST]")
                else:
                    prompt_parts.append(f" {content} </s><s>[INST] ")
            else:
                prompt_parts.append(f"{role.capitalize()}: {content}\n\n")
        
        if format_type != "llama":
            prompt_parts.append("Assistant:")
        
        return "".join(prompt_parts)
    
    def _parse_response(
        self,
        model_family: ModelFamily,
        response_body: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Parse the response body based on model family.
        
        Returns a standardized response dictionary with:
        - content: The generated text
        - stop_reason: Why generation stopped
        - usage: Token usage information
        - raw_response: The full raw response
        """
        result = {
            'content': '',
            'stop_reason': None,
            'usage': {},
            'raw_response': response_body
        }
        
        try:
            if model_family == ModelFamily.NOVA:
                result['content'] = response_body['output']['message']['content'][0]['text']
                result['stop_reason'] = response_body.get('stopReason')
                result['usage'] = response_body.get('usage', {})
                # Check for reasoning traces in Nova reasoning models
                if 'trace' in response_body.get('output', {}):
                    result['reasoning_trace'] = response_body['output']['trace']
                    
            elif model_family == ModelFamily.CLAUDE:
                result['content'] = response_body['content'][0]['text']
                result['stop_reason'] = response_body.get('stop_reason')
                result['usage'] = response_body.get('usage', {})
                
            elif model_family == ModelFamily.MISTRAL:
                result['content'] = response_body['outputs'][0]['text']
                result['stop_reason'] = response_body['outputs'][0].get('stop_reason')
                
            elif model_family == ModelFamily.LLAMA:
                result['content'] = response_body['generation']
                result['stop_reason'] = response_body.get('stop_reason')
                result['usage'] = {
                    'prompt_token_count': response_body.get('prompt_token_count'),
                    'generation_token_count': response_body.get('generation_token_count')
                }
                
            elif model_family == ModelFamily.TITAN:
                result['content'] = response_body['results'][0]['outputText']
                result['stop_reason'] = response_body['results'][0].get('completionReason')
                result['usage'] = {
                    'input_tokens': response_body.get('inputTextTokenCount'),
                    'output_tokens': response_body['results'][0].get('tokenCount')
                }
                
            elif model_family == ModelFamily.COHERE:
                result['content'] = response_body['generations'][0]['text']
                result['stop_reason'] = response_body['generations'][0].get('finish_reason')
                
            elif model_family == ModelFamily.AI21:
                result['content'] = response_body['completions'][0]['data']['text']
                result['stop_reason'] = response_body['completions'][0].get('finishReason')
                
        except (KeyError, IndexError, TypeError) as e:
            logger.error(f"Error parsing response for {model_family}: {e}")
            result['content'] = str(response_body)
        
        return result


# Predefined model configurations for common Bedrock models
PREDEFINED_MODELS = {
    # Amazon Nova models
    "nova-pro": BedrockModelConfig(
        model_id="us.amazon.nova-pro-v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    "nova-lite": BedrockModelConfig(
        model_id="us.amazon.nova-lite-v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    "nova-micro": BedrockModelConfig(
        model_id="us.amazon.nova-micro-v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    
    # Anthropic Claude models
    "claude-3-5-sonnet": BedrockModelConfig(
        model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        model_family=ModelFamily.CLAUDE,
        model_type=ModelType.STANDARD,
        max_tokens=4096,
        temperature=0.7
    ),
    "claude-3-5-haiku": BedrockModelConfig(
        model_id="anthropic.claude-3-5-haiku-20241022-v1:0",
        model_family=ModelFamily.CLAUDE,
        model_type=ModelType.STANDARD,
        max_tokens=4096,
        temperature=0.7
    ),
    "claude-3-opus": BedrockModelConfig(
        model_id="anthropic.claude-3-opus-20240229-v1:0",
        model_family=ModelFamily.CLAUDE,
        model_type=ModelType.STANDARD,
        max_tokens=4096,
        temperature=0.7
    ),
    "claude-3-sonnet": BedrockModelConfig(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        model_family=ModelFamily.CLAUDE,
        model_type=ModelType.STANDARD,
        max_tokens=4096,
        temperature=0.7
    ),
    "claude-3-haiku": BedrockModelConfig(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        model_family=ModelFamily.CLAUDE,
        model_type=ModelType.STANDARD,
        max_tokens=4096,
        temperature=0.7
    ),
    
    # Mistral models
    "mistral-large": BedrockModelConfig(
        model_id="mistral.mistral-large-2407-v1:0",
        model_family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    "mistral-small": BedrockModelConfig(
        model_id="mistral.mistral-small-2402-v1:0",
        model_family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    
    # Meta Llama models
    "llama-3-2-90b": BedrockModelConfig(
        model_id="us.meta.llama3-2-90b-instruct-v1:0",
        model_family=ModelFamily.LLAMA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    "llama-3-2-11b": BedrockModelConfig(
        model_id="us.meta.llama3-2-11b-instruct-v1:0",
        model_family=ModelFamily.LLAMA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
    "llama-3-1-70b": BedrockModelConfig(
        model_id="us.meta.llama3-1-70b-instruct-v1:0",
        model_family=ModelFamily.LLAMA,
        model_type=ModelType.STANDARD,
        max_tokens=2048,
        temperature=0.7
    ),
}


def get_model_config(model_name: str, **kwargs) -> BedrockModelConfig:
    """
    Get a predefined model configuration, with optional parameter overrides.
    
    Args:
        model_name: Name of the predefined model
        **kwargs: Optional parameters to override in the config
        
    Returns:
        BedrockModelConfig object
        
    Raises:
        ValueError: If model_name is not found
    """
    if model_name not in PREDEFINED_MODELS:
        raise ValueError(
            f"Model '{model_name}' not found. "
            f"Available models: {list(PREDEFINED_MODELS.keys())}"
        )
    
    config = PREDEFINED_MODELS[model_name]
    
    # Override parameters if provided
    if kwargs:
        config_dict = config.to_dict()
        config_dict.update(kwargs)
        
        # Reconstruct config with updated values
        config = BedrockModelConfig(
            model_id=config_dict['model_id'],
            model_family=ModelFamily(config_dict['model_family']),
            model_type=ModelType(config_dict['model_type']),
            max_tokens=config_dict.get('max_tokens', 2048),
            temperature=config_dict.get('temperature', 0.7),
            top_p=config_dict.get('top_p', 0.9),
            top_k=config_dict.get('top_k'),
            stop_sequences=config_dict.get('stop_sequences', []),
            reasoning_config=config_dict.get('reasoning_config', {})
        )
    
    return config


if __name__ == "__main__":
    # Example usage
    print("Available predefined models:")
    for model_name in PREDEFINED_MODELS.keys():
        print(f"  - {model_name}")
