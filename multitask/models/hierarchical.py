"""
Multi-task learning model with hierarchical branching.

This module implements a flexible hierarchical branching architecture for multi-task learning.
"""
import os
import numpy as np
import tensorflow as tf
from typing import Optional, Union, Dict, List, Any, Tuple
from multitask.config import ModelConfig, EncoderConfig, EncoderInputType, EncoderIntegration


POOL_EPS = 1e-7


def pool_probabilities(stacked: tf.Tensor, strategy: str, axis: int = 1) -> tf.Tensor:
    """Pool sigmoid probabilities along ``axis`` (the constituent-task axis).

    - 'max' / 'mean' / 'min': the plain reduction. The gradient of 'max'
      reaches only the highest head in each row.
    - 'noisy_or': 1 - prod(1 - p_i), the probability that at least one
      constituent is positive if they were independent. Every head gets a
      gradient, scaled by how much the others leave room for it.
    - 'lse': sigmoid(logsumexp(z_i)) with z_i = logit(p_i), i.e.
      sum(e^z) / (1 + sum(e^z)): 1 - P(none) under a softmax over the
      constituents plus a fixed "none" option with logit 0. A smooth max over
      the logits (temperature 1); each head's gradient share is its softmax
      weight.

    Probabilities are clipped to [1e-7, 1 - 1e-7] before the logs, as Keras
    BCE does.
    """
    if strategy == 'max':
        return tf.reduce_max(stacked, axis=axis)
    if strategy == 'mean':
        return tf.reduce_mean(stacked, axis=axis)
    if strategy == 'min':
        return tf.reduce_min(stacked, axis=axis)
    if strategy in ('noisy_or', 'lse'):
        dtype = stacked.dtype
        p = tf.clip_by_value(tf.cast(stacked, tf.float32), POOL_EPS, 1.0 - POOL_EPS)
        if strategy == 'noisy_or':
            out = 1.0 - tf.exp(tf.reduce_sum(tf.math.log1p(-p), axis=axis))
        else:
            z = tf.math.log(p) - tf.math.log1p(-p)
            out = tf.sigmoid(tf.reduce_logsumexp(z, axis=axis))
        return tf.cast(out, dtype)
    raise ValueError(f"Unknown pooling strategy: {strategy}")

def _get_api_encoder_classes():
    """Lazy-load encoder classes to avoid pulling in optional deps at import time."""
    from .encoders import OpenAIEncoder, CohereEncoder, VoyageEncoder, HFInferenceEncoder
    return {
        EncoderIntegration.OPENAI: OpenAIEncoder,
        EncoderIntegration.COHERE: CohereEncoder,
        EncoderIntegration.VOYAGE: VoyageEncoder,
        EncoderIntegration.HUGGINGFACE_API: HFInferenceEncoder,
    }


class MultiTaskModel(tf.keras.Model):
    """Multi-task learning model with flexible hierarchical branching.
    
    This model supports arbitrary hierarchical task structures where each branch
    can have a different number of children. The architecture consists of:
    
    1. Optional encoder (TensorFlow Hub, HuggingFace, or custom) or pre-computed embeddings
    2. Optional shared layers (common to all tasks)
    3. Hierarchical branching layers (configurable depth and branching factor)
    4. Output layers (one per final task)
    
    Args:
        config: ModelConfig object defining the architecture
        embedding_dim: If using embeddings, their dimension
        num_classes_per_task: Number of classes per task (default: 2 for binary)
        dropout_rate: Dropout rate. Must be set explicitly to use a value
            other than the 0.1 fallback (which matches the default of
            ``TrainingConfig.dropout_rate``). When constructing a model
            alongside a TrainingConfig, pass
            ``dropout_rate=training_config.dropout_rate`` so the two stay
            in sync.
        name: Optional model name
    
    Example:
        >>> # Using TensorFlow Hub
        >>> config = ModelConfig(task_structure=[[2]])
        >>> model = MultiTaskModel(config=config)
        >>> # Using HuggingFace
        >>> model = MultiTaskModel(config=config, encoder='bert-base-uncased')
    """
    
    def __init__(
        self,
        config: ModelConfig,
        embedding_dim: Optional[int] = None,
        num_classes_per_task: Optional[List[int]] = None,
        dropout_rate: Optional[float] = None,
        name: Optional[str] = None,
        **kwargs
    ):
        # 0.1 fallback matches TrainingConfig.dropout_rate's default. To use
        # a value the user set on TrainingConfig, callers should pass
        # dropout_rate=training_config.dropout_rate explicitly here — the
        # model is built before the Trainer, so the trainer can't push it in.
        dropout_rate = dropout_rate if dropout_rate is not None else 0.1

        # Consume encoder overrides before passing kwargs to parent (keras.Model rejects unknown kwargs)
        _encoder_override = kwargs.pop('encoder', None)
        _trainable_encoder_override = kwargs.pop('trainable_encoder', None)

        super().__init__(name=name or "MultiTaskModel", **kwargs)

        self.config = config
        self.encoder_config = self.config.encoder_config
        self._encoder_override = _encoder_override
        self._trainable_encoder_override = _trainable_encoder_override

        # Number of classes per task: constructor overrides config default (config sets [2]*total_outputs when not provided).
        self.num_classes_per_task = (
            num_classes_per_task if num_classes_per_task is not None else self.config.num_classes_per_task
        )

        self.dropout_rate = dropout_rate
        self.task_names = config.task_names
        
        # Validate configuration
        self._validate_config()

        # Resolve embedding_dim: constructor override or from encoder_config (for pre-computed embeddings)
        resolved_embedding_dim = embedding_dim
        if resolved_embedding_dim is None and self.config.encoder_config is not None:
            resolved_embedding_dim = getattr(self.config.encoder_config, "embedding_dim", None)
        self.embedding_dim = resolved_embedding_dim

        # Build encoder (pass resolved dim so pre-computed branch can use it)
        self._build_encoder(resolved_embedding_dim)
        
        # Build architecture
        self._build_shared_layers()
        self._build_branch_layers()
        self._build_output_layers()
    
    def _validate_config(self):
        """Validate model configuration."""
        if any(x < 1 for x in self.num_classes_per_task):
            raise ValueError("num_classes_per_task must be at least 1")
        if not 0 <= self.dropout_rate < 1:
            raise ValueError("dropout_rate must be in range [0, 1)")
    
    def _build_encoder(
        self,
        embedding_dim: Optional[int] = None
    ):
        """Build the encoder component. Encoder specifications should be instantiated in ModelConfig.
        
        Args:
            embedding_dim: If using pre-computed embeddings, the dimension size
        """
        # Constructor override (e.g. from load_model(encoder=...))
        if self._encoder_override is not None:
            if isinstance(self._encoder_override, str):
                self.config.encoder_config = EncoderConfig(
                    encoder=None,
                    encoder_identifier=self._encoder_override,
                    encoder_input_type=self.config.encoder_config.encoder_input_type,
                    encoder_integration=self.config.encoder_config.encoder_integration,
                    trainable_encoder=self._trainable_encoder_override if self._trainable_encoder_override is not None else self.config.encoder_config.trainable_encoder,
                    api_key=self.config.encoder_config.api_key,
                    # load_model passes the saved identifier through here, so keep from_pt or PyTorch-only models
                    # (e.g. the tiny BERTs) fail to reload
                    from_pt=self.config.encoder_config.from_pt,
                )
                self.encoder_config = self.config.encoder_config
            else:
                # Custom Keras layer override
                self.config.encoder_config = EncoderConfig(
                    encoder=self._encoder_override,
                    encoder_identifier=None,
                    encoder_input_type=self.config.encoder_config.encoder_input_type or EncoderInputType.RAW_STRING,
                    encoder_integration=EncoderIntegration.KERAS,
                    trainable_encoder=self._trainable_encoder_override if self._trainable_encoder_override is not None else self.config.encoder_config.trainable_encoder,
                    api_key=self.config.encoder_config.api_key,
                )
                self.encoder_config = self.config.encoder_config

        # Custom Keras encoder
        if self.encoder_config.encoder is not None:
            # Custom encoder already specified
            self.encoder = self.encoder_config.encoder
            self.encoder.trainable = self.encoder_config.trainable_encoder
            self._encoder_identifier = None
            self.encoder_input_type = self.encoder_config.encoder_input_type
            self.encoder_integration = EncoderIntegration.KERAS
            self.encoder_type = EncoderIntegration.KERAS.value
            self.uses_encoder = True
            self.embedding_dim = None

        # Using pre-computed embeddings
        elif self.encoder_config.encoder_identifier is None:
            if embedding_dim is None:
                raise ValueError(
                    "Must specify embedding_dim when not using an encoder. "
                    "Set encoder_config.embedding_dim or pass MultiTaskModel(embedding_dim=...)."
                )
            self.encoder = None
            self.encoder_input_type = None
            self.encoder_integration = None
            self.encoder_type = None
            self._encoder_identifier = None
            self.uses_encoder = False
            self.embedding_dim = embedding_dim

        # Using other pre-trained encoder
        elif self.encoder_config.encoder_identifier is not None:
            encoder_integration = self.encoder_config.encoder_integration
            encoder_identifier = self.encoder_config.encoder_identifier
            self.encoder_integration = encoder_integration
            self._encoder_identifier = encoder_identifier
            trainable_encoder = self.encoder_config.trainable_encoder

            if encoder_integration == EncoderIntegration.TFHUB:
                # TensorFlow Hub model
                import tensorflow_hub as hub
                self.encoder = hub.KerasLayer(
                    encoder_identifier, trainable=trainable_encoder, name='encoder'
                )

                if 'universal-sentence-encoder' in encoder_identifier.lower():
                    self.encoder_input_type = EncoderInputType.RAW_STRING
                else:
                    self.encoder_input_type = EncoderInputType.TFHUB_TOKENS
                self.encoder_type = EncoderIntegration.TFHUB.value

            elif encoder_integration == EncoderIntegration.HUGGINGFACE:
                # HuggingFace model (e.g., 'bert-base-uncased', 'roberta-large')
                try:
                    from transformers import TFAutoModel
                except ImportError:
                    raise ImportError(
                        "HuggingFace transformers library is required for this encoder. "
                        "Install with: pip install transformers>=4.30.0 or pip install multitask[huggingface]"
                    )
                # use_safetensors=False avoids a compatibility bug in transformers when
                # loading TF models from .safetensors with safetensors>=0.5 (safe_open
                # object is not iterable in load_pytorch_state_dict_in_tf2_model).
                # Config overrides such as num_hidden_layers (see EncoderConfig.encoder_kwargs).
                encoder_kwargs = dict(getattr(self.encoder_config, "encoder_kwargs", None) or {})
                try:
                    try:
                        self.encoder = TFAutoModel.from_pretrained(
                            encoder_identifier, name='encoder',
                            use_safetensors=False, from_pt=self.encoder_config.from_pt,
                            **encoder_kwargs
                        )
                    except TypeError:
                        # Older transformers may not accept use_safetensors
                        self.encoder = TFAutoModel.from_pretrained(
                            encoder_identifier, name='encoder',
                            from_pt=self.encoder_config.from_pt,
                            **encoder_kwargs
                        )
                except OSError as e:
                    if not self.encoder_config.from_pt:
                        raise OSError(
                            f"Could not load TensorFlow weights for '{encoder_identifier}'. "
                            "This model may only ship PyTorch weights. "
                            "Try setting from_pt=True in EncoderConfig to convert PyTorch weights on the fly: "
                            f"EncoderConfig(encoder_identifier='{encoder_identifier}', from_pt=True)"
                        ) from e
                    raise
                self.encoder.trainable = trainable_encoder
                self.encoder_input_type = EncoderInputType.HUGGINGFACE_TOKENS
                self.encoder_type = EncoderIntegration.HUGGINGFACE.value

            elif encoder_integration in _get_api_encoder_classes():
                encoder_class = _get_api_encoder_classes().get(encoder_integration)
                self.encoder = encoder_class(model_name=encoder_identifier, name='encoder')
                self.encoder_input_type = EncoderInputType.RAW_STRING
                self.encoder_type = encoder_integration.value

            else:
                raise ValueError(f"Unrecognized encoder integration: {encoder_integration}")

            self.uses_encoder = True
            self.embedding_dim = None

    
    def _encode_input(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        """Encode input through encoder or pass through embeddings.
        
        Args:
            inputs: Raw inputs (text tokens) or pre-computed embeddings
            training: Whether in training mode
            
        Returns:
            Encoded representation
        """
        if self.uses_encoder:
            encoder_output = self.encoder(inputs, training=training)
            
            # Handle different encoder output formats
            if self.encoder_type == 'huggingface':
                # HuggingFace models return objects with attributes
                if hasattr(encoder_output, 'pooler_output') and encoder_output.pooler_output is not None:
                    return encoder_output.pooler_output
                elif hasattr(encoder_output, 'last_hidden_state'):
                    # Use [CLS] token (first token) if no pooler
                    return encoder_output.last_hidden_state[:, 0, :]
                else:
                    # Fallback to first element if it's a tuple/list
                    return encoder_output[0] if isinstance(encoder_output, (tuple, list)) else encoder_output
            elif isinstance(encoder_output, dict):
                # TF Hub dict format
                return encoder_output.get('pooled_output', encoder_output.get('default', encoder_output))
            else:
                # Direct tensor output
                return encoder_output
        else:
            # Already embeddings, just pass through
            return inputs
    
    def _build_shared_layers(self):
        """Build optional shared layers before branching."""
        self.shared_layers = []
        
        if self.config.shared_layer_sizes is not None:
            for i, size in enumerate(self.config.shared_layer_sizes):
                self.shared_layers.append(
                    tf.keras.layers.Dense(size, activation='relu', name=f'shared_dense_{i}')
                )
                self.shared_layers.append(
                    tf.keras.layers.Dropout(self.dropout_rate, name=f'shared_dropout_{i}')
                )
    
    def _build_branch_layers(self):
        """Build hierarchical branching layers based on task_structure."""
        self.branch_layers = []
        
        # Build layers for each branching level
        for level_idx in range(self.config.num_branch_levels):
            level_branches = self.config.get_branches_at_level(level_idx)
            layer_sizes = self.config.get_layer_sizes(level_idx)
            
            # Create layers for each branch at this level
            branch_level_layers = []
            for branch_idx in range(level_branches):
                branch_layers = []
                for layer_idx, size in enumerate(layer_sizes):
                    branch_layers.append(
                        tf.keras.layers.Dense(
                            size, 
                            activation='relu',
                            name=f'branch_L{level_idx}_B{branch_idx}_dense_{layer_idx}'
                        )
                    )
                    branch_layers.append(
                        tf.keras.layers.Dropout(
                            self.dropout_rate,
                            name=f'branch_L{level_idx}_B{branch_idx}_dropout_{layer_idx}'
                        )
                    )
                branch_level_layers.append(branch_layers)
            
            self.branch_layers.append(branch_level_layers)
    
    def _build_output_layers(self):
        """Build output layers for final predictions.
        
        Each task gets one or more output units depending on its type:
        - Binary: 1 unit with sigmoid activation
        - Multiclass: K units with softmax activation
        - Multilabel: K units with sigmoid activation
        """
        self.output_layers = {}
        
        for task_idx in range(self.config.total_outputs):
            task_type = self.config.get_task_type(task_idx)
            num_classes = self.config.get_num_classes_per_task(task_idx)
            output_dim = self.config.get_output_dim_for_task(task_idx)
            task_name = self.task_names[task_idx] if self.task_names else f'task_{task_idx}'
            
            if task_type == 'binary':
                # Binary classification: 1 output with sigmoid
                layer = tf.keras.layers.Dense(
                    output_dim,
                    activation='sigmoid',
                    name=f'{task_name}_output'
                )
            elif task_type == 'multiclass':
                # Multiclass: K outputs with softmax
                layer = tf.keras.layers.Dense(
                    output_dim,
                    activation='softmax',
                    name=f'{task_name}_output'
                )
            elif task_type == 'multilabel':
                # Multilabel: K outputs with sigmoid
                layer = tf.keras.layers.Dense(
                    output_dim,
                    activation='sigmoid',
                    name=f'{task_name}_output'
                )
            elif task_type == 'regression':
                # Regression: 1 output with linear activation
                layer = tf.keras.layers.Dense(
                    output_dim,
                    activation='linear',
                    name=f'{task_name}_output'
                )
            else:
                raise ValueError(f"Unknown task_type: {task_type}")
            
            self.output_layers[task_name] = layer
    
    def _compute_pooled_outputs(
        self,
        output_dict: Dict[str, tf.Tensor]
    ) -> Dict[str, tf.Tensor]:
        """Compute pooled outputs from individual task outputs.
        
        For each pool defined in config.output_pools, gathers the constituent
        task outputs, stacks them, and applies the configured pooling operation
        (max, mean, or min) along the task axis.
        
        This is called at the end of the forward pass. Pooled outputs are
        inference-only derived values — they are not part of the training loss.
        
        Args:
            output_dict: Dictionary of task_name -> output tensor from the
                         architectural output layers.
                         
        Returns:
            Dictionary of pool_name -> pooled tensor. Empty dict if no pools
            are configured. Each pooled tensor has the same shape as the
            constituent task outputs (typically [batch_size, 1] for binary).
        """
        if not self.config.has_pools:
            return {}
        
        pooled = {}
        for pool_name in self.config.pool_names:
            pool_cfg = self.config.get_pool_config(pool_name)
            
            # Gather task tensors and stack along a new axis.
            # Each tensor is typically [batch_size, output_dim].
            # After stacking: [batch_size, num_constituent_tasks, output_dim]
            constituent_tensors = [output_dict[t] for t in pool_cfg['tasks']]
            stacked = tf.stack(constituent_tensors, axis=1)
            
            # Apply the pooling operation along the task axis.
            pooled[pool_name] = pool_probabilities(stacked, pool_cfg['strategy'], axis=1)
        
        return pooled
    
    def call(
        self, 
        inputs: Union[tf.Tensor, Dict[str, tf.Tensor]], 
        training: Optional[bool] = None
    ) -> Dict[str, tf.Tensor]:
        """Forward pass through the hierarchical model.
        
        Args:
            inputs: Either preprocessed text tokens (if using encoder) or 
                    pre-computed embeddings
            training: Whether in training mode
            
        Returns:
            Dictionary mapping task names to outputs (tasks + optional pools)
        """
        # Encode input
        x = self._encode_input(inputs, training=training)
        return self.forward_from_encoding(x, training=training)

    def forward_from_encoding(
        self,
        x: tf.Tensor,
        training: Optional[bool] = None
    ) -> Dict[str, tf.Tensor]:
        """Run the shared, branch and output layers on an already-encoded batch.

        Args:
            x: Encoded representation, as returned by ``_encode_input``
            training: Whether in training mode

        Returns:
            Dictionary mapping task names to outputs (tasks + optional pools)
        """
        # Apply shared layers
        for layer in self.shared_layers:
            x = layer(x, training=training)
        
        # Store representation from shared layers
        shared_rep = x
        
        # Process hierarchical branches
        branch_reps = [shared_rep]  # Start with shared representation
        
        for level_idx, level_layers in enumerate(self.branch_layers):
            next_level_reps = []
            
            # Determine which parent representations to use
            if level_idx == 0:
                # First level: all branches use shared representation
                num_parent_branches = 1
                parent_start_idx = 0
            else:
                # Subsequent levels: each branch uses its parent's representation
                num_parent_branches = self.config.get_branches_at_level(level_idx - 1)
                parent_start_idx = 0
            
            # Process each branch at this level
            branch_idx_in_level = 0
            for parent_idx in range(num_parent_branches):
                parent_rep = branch_reps[parent_start_idx + parent_idx] if level_idx > 0 else shared_rep
                num_children = self.config.task_structure[level_idx][parent_idx]
                
                # Create representation for each child branch
                for child_idx in range(num_children):
                    x = parent_rep
                    for layer in level_layers[branch_idx_in_level]:
                        x = layer(x, training=training)
                    next_level_reps.append(x)
                    branch_idx_in_level += 1
            
            branch_reps = next_level_reps
        
        # Apply output layers to final branch representations
        # Return as dictionary mapping task names to outputs
        output_dict = {}
        for task_idx, branch_rep in enumerate(branch_reps):
            task_name = self.task_names[task_idx] if self.task_names else f'task_{task_idx}'
            output = self.output_layers[task_name](branch_rep, training=training)
            output_dict[task_name] = output
        
        # Compute pooled outputs (inference-only derived predictions).
        # These are appended to the same dict so downstream code (predict,
        # evaluate) gets both individual and pooled outputs in one place.
        pooled_outputs = self._compute_pooled_outputs(output_dict)
        output_dict.update(pooled_outputs)
        
        return output_dict
    
    def _untracked_encoder_weights(self, trainable_only: bool = False) -> List[tf.Variable]:
        """Encoder weights that Keras doesn't count as this model's own.

        transformers builds its TF models (TFAutoModel) with tf-keras (Keras 2), even when ``tf.keras`` is Keras 3.
        A Keras 3 model doesn't collect the weights of a tf-keras model stored as an attribute, so a Hugging Face
        encoder's weights are missing from ``trainable_variables``, ``weights``, ``get_weights()`` and
        ``save_weights()``. Without adding them back, the encoder never trains, early stopping restores everything
        but the encoder, and saving drops its fine-tuned weights.

        Returns an empty list when Keras already tracks the encoder (a Keras 3 encoder, or ``TF_USE_LEGACY_KERAS=1``),
        so callers can always add the result. With ``trainable_only``, returns only trainable weights, and none when
        the encoder is frozen (``trainable_encoder=False``).
        """
        encoder = getattr(self, 'encoder', None)
        if not getattr(self, 'uses_encoder', False) or encoder is None or not hasattr(encoder, 'weights'):
            return []
        if trainable_only:
            if not encoder.trainable:
                return []
            tracked, candidates = self.trainable_variables, encoder.trainable_weights
        else:
            tracked, candidates = self.weights, encoder.weights
        tracked_ids = {id(v) for v in tracked}
        return [v for v in candidates if id(v) not in tracked_ids]

    def get_weights(self) -> List[np.ndarray]:
        """Keras' weights plus any untracked encoder weights (see ``_untracked_encoder_weights``), so callbacks that
        snapshot and restore weights, such as EarlyStopping(restore_best_weights=True), include the encoder."""
        return super().get_weights() + [v.numpy() for v in self._untracked_encoder_weights()]

    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Inverse of ``get_weights``: Keras' weights first, then any untracked encoder weights."""
        extra = self._untracked_encoder_weights()
        n_keras = len(weights) - len(extra)
        if n_keras != len(self.weights):
            raise ValueError(
                f"set_weights got {len(weights)} arrays, but the model has {len(self.weights)} Keras weights plus "
                f"{len(extra)} encoder weights Keras doesn't track; pass the list from get_weights()"
            )
        super().set_weights(weights[:n_keras])
        for variable, value in zip(extra, weights[n_keras:]):
            variable.assign(value)

    def load_untracked_encoder_weights(self, path: str) -> None:
        """Restore the encoder weights that ``save`` writes to ``encoder_weights.npz``, in the same order."""
        extra = self._untracked_encoder_weights()
        with np.load(path) as stored:
            values = [stored[f'arr_{i}'] for i in range(len(stored.files))]
        if len(values) != len(extra):
            raise ValueError(
                f"{path} has {len(values)} encoder weights, but this model's encoder has {len(extra)}. "
                "Was it saved with a different encoder?"
            )
        for variable, value in zip(extra, values):
            variable.assign(value)

    def train_step(self, data):
        """Custom training step to filter out pooled outputs before loss computation."""
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None

        task_names = self.task_names or [f'task_{i}' for i in range(self.config.total_outputs)]

        with tf.GradientTape() as tape:
            # Forward pass (Outputs all keys, including pools)
            y_pred = self(x, training=True)
            
            # --- KERAS 3 STRICT STRUCTURE FIX ---
            # Filter out derived pools so y_pred matches the exact keys of y_true
            y_pred_filtered = {k: y_pred[k] for k in task_names}
            
            # Compute loss using ONLY the matched architectural tasks
            loss = self._mtl_loss_fn(y, y_pred_filtered)
            
        # Track loss for Keras metrics/progress bar
        for metric in self.metrics:
            if metric.name == 'loss':
                metric.update_state(loss)
                break

        # Compute gradients and update weights, including a Hugging Face encoder's (see _untracked_encoder_weights)
        variables = list(self.trainable_variables) + self._untracked_encoder_weights(trainable_only=True)
        gradients = tape.gradient(loss, variables)
        self.optimizer.apply_gradients(zip(gradients, variables))

        # Update metrics manually to support masked labels (ModelConfig.mask_value)
        for metric in self.metrics:
            if metric.name == 'loss' or metric.name.endswith('_loss'):
                continue

            matched_task = next((t for t in task_names if metric.name.startswith(t)), None)
            if matched_task is None or matched_task not in y or matched_task not in y_pred_filtered:
                continue

            y_true = y[matched_task]
            y_hat = y_pred_filtered[matched_task]

            mask = tf.not_equal(tf.reshape(y_true, [-1]), self.config.mask_value)
            if tf.reduce_any(mask):
                y_true_masked = tf.boolean_mask(y_true, mask)
                y_hat_masked  = tf.boolean_mask(y_hat,  mask)
                metric.update_state(y_true_masked, y_hat_masked)

        return {'loss': loss, **{m.name: m.result() for m in self.metrics}}

    def test_step(self, data):
        """Custom evaluation step to filter out pooled outputs before loss computation."""
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None

        task_names = self.task_names or [f'task_{i}' for i in range(self.config.total_outputs)]

        # Forward pass (Outputs all keys, including pools)
        y_pred = self(x, training=False)
        
        # --- KERAS 3 STRICT STRUCTURE FIX ---
        # Filter out derived pools so y_pred matches the exact keys of y_true
        y_pred_filtered = {k: y_pred[k] for k in task_names}
        
        # Compute loss using ONLY the matched architectural tasks
        loss = self._mtl_loss_fn(y, y_pred_filtered)


        # Update metrics manually to support masked labels (ModelConfig.mask_value)
        for metric in self.metrics:
            if metric.name == 'loss':
                metric.update_state(loss)
                continue
            if metric.name.endswith('_loss'):
                continue

            matched_task = next((t for t in task_names if metric.name.startswith(t)), None)
            if matched_task is None or matched_task not in y or matched_task not in y_pred_filtered:
                continue

            y_true = y[matched_task]
            y_hat = y_pred_filtered[matched_task]

            mask = tf.not_equal(tf.reshape(y_true, [-1]), self.config.mask_value)
            if tf.reduce_any(mask):
                y_true_masked = tf.boolean_mask(y_true, mask)
                y_hat_masked  = tf.boolean_mask(y_hat,  mask)
                metric.update_state(y_true_masked, y_hat_masked)
        
        return {'loss': loss, **{m.name: m.result() for m in self.metrics}}
    
    def get_config(self) -> Dict[str, Any]:
        """Get model configuration for serialization."""
        config = super().get_config()
        config.update({
            'num_classes_per_task': self.num_classes_per_task,
            'dropout': self.dropout_rate,
            'config': {
                'task_structure': self.config.task_structure,
                'shared_layer_sizes': self.config.shared_layer_sizes,
                'branch_layer_sizes': self.config.branch_layer_sizes,
                'default_layer_sizes': self.config.default_layer_sizes,
                'trainable_encoder': self.encoder_config.trainable_encoder,
                'pooling_strategy': self.config.pooling_strategy,
                'output_pools': self.config.output_pools,
            },
            'uses_encoder': self.uses_encoder,
            'embedding_dim': self.embedding_dim,
        })
        return config
    
    def summary_tree(self) -> str:
        """Generate a human-readable summary of the branching structure.
        
        Returns:
            String representation of the hierarchical structure
        """
        lines = ["Hierarchical Multi-Task Model Structure:"]
        lines.append("=" * 50)
        
        if self.uses_encoder:
            lines.append(f"Encoder: {self.encoder_type or 'keras'} ({self.encoder_integration})")
        else:
            lines.append(f"Input: Pre-computed Embeddings (dim={self.embedding_dim})")
        
        if self.shared_layers:
            lines.append(f"\nShared Layers: {len(self.shared_layers) // 2} dense layers")
        
        lines.append("\nHierarchical Branching:")
        for level_idx, level_structure in enumerate(self.config.task_structure):
            indent = "  " * level_idx
            lines.append(f"{indent}Level {level_idx}: {level_structure}")
        
        lines.append(f"\nTotal Outputs: {self.config.total_outputs}")
        
        # Show output pools if configured
        if self.config.has_pools:
            lines.append(f"\nOutput Pools ({len(self.config.pool_names)}):")
            for pool_name in self.config.pool_names:
                pool_cfg = self.config.get_pool_config(pool_name)
                lines.append(
                    f"  {pool_name}: {pool_cfg['strategy']}({len(pool_cfg['tasks'])} tasks) "
                    f"-> {pool_cfg['task_type']}"
                )
        
        lines.append("=" * 50)
        
        return "\n".join(lines)
    
    def get_task_info(self) -> List[Dict[str, Any]]:
        """Get information about each task output.
        
        Returns a list where each element corresponds to a model output and contains:
        - 'output_idx': The index of this output in the model's output tensor
        - 'name': Task name if task_names provided, otherwise 'task_{idx}'
        - 'parent_branch_path': List of branch indices tracing from root to this output
        
        The parent_branch_path shows the hierarchical path through the branching structure.
        For example, [1, 2] means this output came from the 3rd child (index 2) of the 
        2nd parent branch (index 1).
        
        Returns:
            List of dictionaries with task information
            
        Example:
            >>> config = ModelConfig(
            ...     task_structure=[[3], [2, 5, 3]],
            ...     task_names=['P1', 'P2', 'I1', 'I2', 'I3', 'I4', 'I5', 'W1', 'W2', 'W3']
            ... )
            >>> model = MultiTaskModel(config)
            >>> info = model.get_task_info()
            >>> info[0]
            {'output_idx': 0, 'name': 'P1', 'parent_branch_path': [0, 0]}
            >>> info[7]
            {'output_idx': 7, 'name': 'W1', 'parent_branch_path': [2, 0]}
        """
        task_info = []
        output_idx = 0
        
        # Get the final level of the hierarchy (the one that produces outputs)
        final_level = self.config.task_structure[-1]
        
        # Trace back through the hierarchy to find parent paths
        # We need to work through the structure to map each output to its parent path
        
        if len(self.config.task_structure) == 1:
            # Simple case: only one level, each output is a direct branch
            for branch_idx in range(final_level[0]):
                task_info.append({
                    'output_idx': output_idx,
                    'name': self.task_names[output_idx] if self.task_names else f'task_{output_idx}',
                    'parent_branch_path': [branch_idx]
                })
                output_idx += 1
        else:
            # Multi-level hierarchy: trace through the structure
            # Build paths by traversing the hierarchy level by level
            parent_paths = self._build_parent_paths()
            
            for path in parent_paths:
                task_info.append({
                    'output_idx': output_idx,
                    'name': self.task_names[output_idx] if self.task_names else f'task_{output_idx}',
                    'parent_branch_path': path
                })
                output_idx += 1
        
        return task_info
    
    def get_pool_info(self) -> List[Dict[str, Any]]:
        """Get information about each output pool.
        
        Returns a list where each element corresponds to a pooled output:
        - 'name': Pool name
        - 'strategy': Pooling operation ('max', 'mean', 'min', 'noisy_or', 'lse')
        - 'task_type': Type of the pooled output ('binary', etc.)
        - 'num_classes': Number of classes for the pooled output
        - 'constituent_tasks': List of task names that are pooled
        
        Returns:
            List of dictionaries with pool information, or empty list if
            no pools are configured.
        """
        if not self.config.has_pools:
            return []
        
        pool_info = []
        for pool_name in self.config.pool_names:
            pool_cfg = self.config.get_pool_config(pool_name)
            pool_info.append({
                'name': pool_name,
                'strategy': pool_cfg['strategy'],
                'task_type': pool_cfg['task_type'],
                'num_classes': pool_cfg['num_classes'],
                'constituent_tasks': pool_cfg['tasks'],
            })
        
        return pool_info
    
    def _build_parent_paths(self) -> List[List[int]]:
        """Build the hierarchical paths for all outputs.
        
        Returns:
            List of paths, where each path is a list of branch indices from root to leaf
        """
        paths = []
        
        # Start with paths at level 0 (initial branches)
        num_initial_branches = self.config.task_structure[0][0]
        current_paths = [[i] for i in range(num_initial_branches)]
        
        # Traverse through each level
        for level_idx in range(1, len(self.config.task_structure)):
            next_paths = []
            level_structure = self.config.task_structure[level_idx]
            
            # For each parent path, add children according to level_structure
            structure_idx = 0
            for parent_path in current_paths:
                num_children = level_structure[structure_idx]
                
                # Create a path for each child
                for child_idx in range(num_children):
                    child_path = parent_path + [child_idx]
                    next_paths.append(child_path)
                
                structure_idx += 1
            
            current_paths = next_paths
        
        return current_paths 
       
    def flatten_outputs(
        self,
        output_dict: Dict[str, tf.Tensor]
    ) -> Tuple[tf.Tensor, Dict[str, Tuple[int, int]]]:
        """Convert dictionary outputs to concatenated tensor for external tools.
        
        Useful when integrating with external tools that expect tensor outputs.
        Concatenates only the architectural task outputs (in the model's
        ``task_names`` order) — pooled outputs are not included since they
        are derived from task outputs and would duplicate information.
        :meth:`unflatten_outputs` reconstructs tasks in the same order and
        re-derives pools, making the round-trip lossless for task columns.

        Args:
            output_dict: Dictionary output from model.predict() or model().
                         Pool keys, if present, are ignored.

        Returns:
            Tuple of:
                - concatenated_tensor: [batch_size, total_output_dims]
                - task_indices: Dict mapping each task name to
                  ``(start_col, end_col)`` in the concatenated tensor

        Example:
            >>> predictions = model.predict(data)  # Returns dict
            >>> tensor, indices = model.flatten_outputs(predictions)
            >>> # tensor shape might be [32, 14] for mixed binary/multiclass
            >>> # indices = {'task_0': (0, 1), 'task_1': (1, 2), 'task_2': (2, 7), ...}
        """
        # Use the model's task_names order so flatten/unflatten roundtrip
        # exactly. Sorted alphabetical order would scramble columns relative
        # to unflatten_outputs, which iterates self.task_names.
        task_names = self.task_names or [f'task_{i}' for i in range(self.config.total_outputs)]
        tensors = [output_dict[name] for name in task_names]
        concatenated = tf.concat(tensors, axis=1)

        # Track where each task's output is
        task_indices = {}
        start = 0
        for task_name in task_names:
            num_dims = output_dict[task_name].shape[-1]
            task_indices[task_name] = (start, start + num_dims)
            start += num_dims

        return concatenated, task_indices
    
    def unflatten_outputs(
        self,
        concatenated_tensor: tf.Tensor
    ) -> Dict[str, tf.Tensor]:
        """Convert concatenated tensor back to dictionary format.

        Reconstructs architectural task columns in the model's ``task_names``
        order — matching :meth:`flatten_outputs` — then re-derives pooled
        outputs via ``_compute_pooled_outputs``. The round-trip
        ``unflatten_outputs(flatten_outputs(d)[0])`` recovers the task entries
        of ``d`` and re-emits its pool entries.

        Args:
            concatenated_tensor: Tensor output shape [batch_size, total_output_dims]
            
        Returns:
            Dictionary with task outputs matching original structure,
            plus pooled outputs if configured.
            
        Example:
            >>> external_result = external_tool(tensor_output)
            >>> output_dict = model.unflatten_outputs(external_result)
            >>> # output_dict['task_0'] has shape [batch_size, 1]
            >>> # output_dict['task_2'] has shape [batch_size, 5]
            >>> # output_dict['propaganda'] has shape [batch_size, 1]  (if pooled)
        """
        task_names = self.task_names or [f'task_{i}' for i in range(self.config.total_outputs)]

        # First, unflatten the architectural task outputs
        output_dict = {}
        start = 0
        for task_idx, task_name in enumerate(task_names):
            output_dim = self.config.get_output_dim_for_task(task_idx)
            output_dict[task_name] = concatenated_tensor[:, start:start+output_dim]
            start += output_dim

        # Then derive pooled outputs from the unflattened task outputs
        pooled_outputs = self._compute_pooled_outputs(output_dict)
        output_dict.update(pooled_outputs)

        return output_dict
    
    def validate_dataset(
        self,
        dataset: tf.data.Dataset,
        num_batches: int = 3,
        verbose: bool = True
    ) -> bool:
        """Validate dataset format and structure before training.
        
        Checks:
        - Dataset yields (inputs, labels_dict) tuples
        - Input format matches model type (dict for encoder, tensor for embeddings)
        - Input shapes are reasonable
        - Labels dict has correct structure and task names
        - Label shapes and values are valid for their task types
        - Batch consistency across multiple batches
        
        Args:
            dataset: TensorFlow Dataset to validate
            num_batches: Number of batches to sample for validation (default: 3)
            verbose: Whether to print validation results (default: True)
            
        Returns:
            True if validation passes
            
        Raises:
            ValueError: With detailed error message if validation fails
        """
        if verbose:
            print("\nValidating dataset structure...")
            print("=" * 60)
        
        batch_count = 0
        last_batch_sizes = []
        
        try:
            for inputs, labels_dict in dataset.take(num_batches):
                batch_count += 1
                # Get batch size from inputs
                if isinstance(inputs, (list, tuple)):
                    batch_size = inputs[0].shape[0]
                elif isinstance(inputs, dict):
                    batch_size = next(iter(inputs.values())).shape[0]
                else:
                    batch_size = inputs.shape[0]
                last_batch_sizes.append(batch_size)
                
                # ===== VALIDATE INPUTS =====
                if self.uses_encoder:
                    # Expecting dict (BERT-style) or tensor input
                    if isinstance(inputs, dict):
                        # Dict input (typical for BERT)
                        for key, value in inputs.items():
                            if not tf.is_tensor(value):
                                raise ValueError(
                                    f"Input dict value for key '{key}' is not a tensor. "
                                    f"Type: {type(value)}"
                                )
                            if len(value.shape) < 2:
                                raise ValueError(
                                    f"Input tensor '{key}' has shape {value.shape}. "
                                    f"Expected at least 2D (batch_size, sequence_length)."
                                )
                            if value.shape[0] != batch_size:
                                raise ValueError(
                                    f"Batch size mismatch in input '{key}': "
                                    f"{value.shape[0]} vs {batch_size}"
                                )
                    elif tf.is_tensor(inputs):
                        # Tensor input
                        if self.encoder_input_type == EncoderInputType.RAW_STRING:
                            # Raw string encoders (e.g., API or USE) expect 1D [batch_size] string tensors
                            if len(inputs.shape) != 1:
                                raise ValueError(
                                    f"Raw string encoder input has shape {inputs.shape}. "
                                    f"Expected 1D tensor [batch_size] of dtype tf.string."
                                )
                        else:
                            if len(inputs.shape) < 2:
                                raise ValueError(
                                    f"Input tensor has shape {inputs.shape}. "
                                    f"Expected at least 2D (batch_size, sequence_length)."
                                )
                    else:
                        raise ValueError(
                            f"Input must be dict or tensor. Got {type(inputs)}"
                        )
                else:
                    # Expecting embedding tensor
                    if not tf.is_tensor(inputs):
                        raise ValueError(
                            f"Model uses embeddings but input is {type(inputs)}. "
                            f"Expected tensor shape [batch_size, {self.embedding_dim}]"
                        )
                    if len(inputs.shape) != 2:
                        raise ValueError(
                            f"Embedding input must be 2D but got shape {inputs.shape}. "
                            f"Expected [batch_size, embedding_dim]"
                        )
                    if inputs.shape[1] != self.embedding_dim:
                        raise ValueError(
                            f"Embedding dimension mismatch: got {inputs.shape[1]}, "
                            f"expected {self.embedding_dim}"
                        )
                
                # ===== VALIDATE LABELS =====
                if not isinstance(labels_dict, dict):
                    raise ValueError(
                        f"Labels must be a dictionary mapping task names to label tensors. "
                        f"Got {type(labels_dict)}"
                    )
                
                # Check task names
                expected_task_names = set(self.task_names) if self.task_names else set(f'task_{i}' for i in range(self.config.total_outputs))
                actual_task_names = set(labels_dict.keys())
                
                if expected_task_names != actual_task_names:
                    raise ValueError(
                        f"Label task names mismatch.\n"
                        f"Expected: {sorted(expected_task_names)}\n"
                        f"Got: {sorted(actual_task_names)}"
                    )
                
                # Validate each task's labels.
                # Iterate in the model's task order so task_idx aligns with
                # config.task_types / config.num_classes_per_task. Sorting the
                # dict keys here would misalign the index lookup whenever
                # task_names aren't already alphabetical.
                model_task_names = self.task_names or [f'task_{i}' for i in range(self.config.total_outputs)]
                for task_idx, task_name in enumerate(model_task_names):
                    labels = labels_dict[task_name]
                    real_idx = (self.task_names.index(task_name)
                                if self.task_names else
                                sorted(labels_dict.keys()).index(task_name))
                    task_type = self.config.get_task_type(real_idx)
                    num_classes = self.config.get_num_classes_per_task(real_idx)
                    
                    # Check tensor
                    if not tf.is_tensor(labels):
                        raise ValueError(
                            f"Labels for '{task_name}' must be tensor, got {type(labels)}"
                        )
                    
                    # Check batch size matches
                    if labels.shape[0] != batch_size:
                        raise ValueError(
                            f"Labels batch size mismatch for '{task_name}': "
                            f"{labels.shape[0]} vs {batch_size}"
                        )
                    
                    # Check shape and values based on task type
                    if task_type == 'binary':
                        # Binary: [batch_size] or [batch_size, 1], values in {0, 1, -1}
                        if len(labels.shape) == 2 and labels.shape[1] != 1:
                            raise ValueError(
                                f"Binary task '{task_name}' has shape {labels.shape}. "
                                f"Expected [batch_size] or [batch_size, 1]"
                            )
                        
                        label_values = tf.unique(tf.reshape(labels, [-1]))[0].numpy()
                        invalid_values = [v for v in label_values if v not in [-1, 0, 1]]
                        if invalid_values:
                            raise ValueError(
                                f"Binary task '{task_name}' has invalid values {invalid_values}. "
                                f"Expected 0, 1, or -1 (mask)"
                            )
                    
                    elif task_type == 'multiclass':
                        # Multiclass: [batch_size], values in {0..K-1, -1}
                        if len(labels.shape) != 1:
                            raise ValueError(
                                f"Multiclass task '{task_name}' has shape {labels.shape}. "
                                f"Expected [batch_size] (class indices)"
                            )
                        
                        label_values = tf.unique(labels)[0].numpy()
                        valid_values = set(range(num_classes)) | {-1}
                        invalid_values = [v for v in label_values if v not in valid_values]
                        if invalid_values:
                            raise ValueError(
                                f"Multiclass task '{task_name}' (num_classes={num_classes}) "
                                f"has invalid values {invalid_values}. "
                                f"Expected 0..{num_classes-1} or -1 (mask)"
                            )
                    
                    elif task_type == 'multilabel':
                        # Multilabel: [batch_size, num_classes], values in {0, 1, -1}
                        if len(labels.shape) != 2 or labels.shape[1] != num_classes:
                            raise ValueError(
                                f"Multilabel task '{task_name}' has shape {labels.shape}. "
                                f"Expected [batch_size, {num_classes}]"
                            )
                        
                        label_values = tf.unique(tf.reshape(labels, [-1]))[0].numpy()
                        invalid_values = [v for v in label_values if v not in [-1, 0, 1]]
                        if invalid_values:
                            raise ValueError(
                                f"Multilabel task '{task_name}' has invalid values {invalid_values}. "
                                f"Expected 0, 1, or -1 (mask)"
                            )
                    
                    elif task_type == 'regression':
                        # Regression: [batch_size] or [batch_size, 1], any float value
                        # Only validate shape, not value range (any float is valid)
                        if len(labels.shape) == 2 and labels.shape[1] != 1:
                            raise ValueError(
                                f"Regression task '{task_name}' has shape {labels.shape}. "
                                f"Expected [batch_size] or [batch_size, 1]"
                            )
                    
                    # Warn if all labels are masked
                    
                    num_valid = tf.reduce_sum(tf.cast(labels != self.config.mask_value, tf.int32)).numpy()
                    if num_valid == 0:
                        if verbose:
                            print(f"Warning: All labels are masked (-1) for task '{task_name}'")
                
                if verbose:
                    print(f"Batch {batch_count}: inputs OK, {len(labels_dict)} task labels OK")
        
        except StopIteration:
            if batch_count == 0:
                raise ValueError("Dataset is empty!")
        except Exception as e:
            if verbose:
                print(f"\nValidation failed:")
                print(f"   {str(e)}")
                print("=" * 60 + "\n")
            raise
        
        # Check batch consistency
        if len(last_batch_sizes) > 1 and len(set(last_batch_sizes[:-1])) > 1:
            if verbose:
                print(f"\nWarning: Batch sizes vary: {last_batch_sizes}")
        
        if verbose:
            print("=" * 60)
            print(f"Dataset validation passed! ({batch_count} batches sampled)")
            print("=" * 60 + "\n")
        
        return True
    
    def save(self, filepath: str, save_format: str = 'tf', thresholds: Optional[Dict[str, Optional[float]]] = None) -> None:
        """Save model with all necessary components for deployment.
        
        Saves:
        - Model weights (architecture + parameters)
        - Model config (task structure, types, num classes)
        - Encoder information (type, URL/model name)
        - Optimized thresholds (if provided)
        - Model metadata
        
        Args:
            filepath: Directory path to save model artifacts
            save_format: Format to save weights ('tf' or 'h5')
            thresholds: Optional dict of task_name -> threshold values for classification.
                       Essential for binary/multilabel tasks. If None, thresholds must be
                       provided during inference via evaluate() or predict().
            
        Example:
            >>> # Save with optimized thresholds
            >>> history, thresholds = trainer.fit(train_ds, val_ds, optimize_thresholds=True)
            >>> model.save('my_model', thresholds=thresholds)
            >>> 
            >>> # Load later
            >>> from multitask import load_model
            >>> model = load_model('my_model')  # Thresholds included
        """
        import json
        import os
        
        # Create save directory
        os.makedirs(filepath, exist_ok=True)
        
        # Save model weights (Keras 3 requires path to end in .weights.h5)
        weights_path = os.path.join(filepath, 'weights.weights.h5')
        self.save_weights(weights_path)

        # save_weights leaves out a Hugging Face encoder's weights (see _untracked_encoder_weights), so save them too.
        # Otherwise loading would put the trained heads on top of the original pretrained encoder.
        encoder_weights = self._untracked_encoder_weights()
        encoder_weights_path = None
        if encoder_weights:
            encoder_weights_path = os.path.join(filepath, 'encoder_weights.npz')
            np.savez(encoder_weights_path, *[v.numpy() for v in encoder_weights])

        # Save ModelConfig (flat encoder keys for backward compat with load)
        config_dict = {
            'task_structure': self.config.task_structure,
            'task_types': self.config.task_types,
            'num_classes_per_task': self.num_classes_per_task,
            'task_names': self.config.task_names,
            'shared_layer_sizes': self.config.shared_layer_sizes,
            'branch_layer_sizes': self.config.branch_layer_sizes,
            'default_layer_sizes': self.config.default_layer_sizes,
            'pooling_strategy': self.config.pooling_strategy,
            'output_pools': self.config.output_pools,
            'mask_value': self.config.mask_value,
            'standardize_regression': self.config.standardize_regression,
            **self.config.encoder_config.to_dict_for_save(),
        }
        
        with open(os.path.join(filepath, 'config.json'), 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        # Save metadata (encoder info, model settings)
        metadata = {
            'encoder_type': self.encoder_type,
            'uses_encoder': self.uses_encoder,
            'embedding_dim': self.embedding_dim,
            'num_classes_per_task': self.num_classes_per_task,
            'dropout_rate': self.dropout_rate,
        }
        
        # Save encoder identifier if using encoder
        if self.uses_encoder and hasattr(self, '_encoder_identifier'):
            metadata['encoder_identifier'] = self._encoder_identifier
        
        with open(os.path.join(filepath, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save thresholds if provided
        if thresholds is not None:
            with open(os.path.join(filepath, 'thresholds.json'), 'w') as f:
                json.dump(thresholds, f, indent=2)
        
        # Save regression standardization stats if available
        if hasattr(self, '_regression_stats') and self._regression_stats:
            with open(os.path.join(filepath, 'regression_stats.json'), 'w') as f:
                json.dump(self._regression_stats, f, indent=2)
            print(f"  - Regression stats: {os.path.join(filepath, 'regression_stats.json')}")
        
        print(f"Model saved to {filepath}/")
        print(f"  - Weights: {weights_path}")
        if encoder_weights_path is not None:
            print(f"  - Encoder weights: {encoder_weights_path}")
        print(f"  - Config: {os.path.join(filepath, 'config.json')}")
        print(f"  - Metadata: {os.path.join(filepath, 'metadata.json')}")
        if thresholds is not None:
            print(f"  - Thresholds: {os.path.join(filepath, 'thresholds.json')}")
        # print(f"  - Weights: {weights_path}")
        # print(f"  - Config: {os.path.join(filepath, 'config.json')}")
        # print(f"  - Metadata: {os.path.join(filepath, 'metadata.json')}")
        
    def load_task_weights(self, weights_path: str):
        """
        User-friendly weight loader.
        Keras 3 load_weights() returns None (no status object).
        """
        if not os.path.exists(weights_path):
            for ext in ['.weights.h5', '.h5']:
                if os.path.exists(weights_path + ext):
                    weights_path = weights_path + ext
                    break
        try:
            result = self.load_weights(weights_path)
            if result is not None:
                status = result.expect_partial()
                status.assert_existing_objects_matched()
            print(f"Successfully validated and loaded weights from {weights_path}")
        # Catching the base OpError ensures that low-level C++ errors like
        # 'sstable' or 'tensor slice' issues are wrapped in our friendly message.
        except (tf.errors.OpError, tf.errors.DataLossError, AssertionError, ValueError) as e:
            raise ValueError(
                "Model architecture mismatch: The weights file you are trying to load "
                "does not match the 'task_structure' defined in your current ModelConfig. "
                "Ensure you are using the same hierarchy used during training."
            ) from e
