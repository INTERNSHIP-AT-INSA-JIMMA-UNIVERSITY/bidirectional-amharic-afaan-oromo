
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn

from src import config


# ============================================================
# 1. SINUSOIDAL POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):
    """
    Adds sinusoidal positional information to token embeddings.

    Input shape:
        (batch_size, sequence_length, d_model)
    """

    def __init__(
        self,
        d_model: int,
        dropout: float,
        max_length: int,
    ) -> None:
        super().__init__()

        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(
                "d_model must be a positive even number."
            )

        if max_length <= 0:
            raise ValueError(
                "max_length must be positive."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in [0.0, 1.0)."
            )

        self.dropout = nn.Dropout(dropout)

        position = torch.arange(
            max_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / d_model)
        )

        encoding = torch.zeros(
            max_length,
            d_model,
            dtype=torch.float32,
        )

        encoding[:, 0::2] = torch.sin(
            position * div_term
        )

        encoding[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
            persistent=False,
        )

    def forward(self, embeddings: Tensor) -> Tensor:

        if embeddings.ndim != 3:
            raise ValueError(
                "Expected embeddings with shape "
                "(batch_size, sequence_length, d_model)."
            )

        sequence_length = embeddings.size(1)

        if sequence_length == 0:
            raise ValueError(
                "Embedding sequence cannot be empty."
            )

        if sequence_length > self.encoding.size(1):
            raise ValueError(
                "Sequence exceeds positional encoding limit."
            )

        if embeddings.size(-1) != self.encoding.size(-1):
            raise ValueError(
                "Embedding dimension mismatch."
            )

        encoding = self.encoding[
            :, :sequence_length
        ].to(
            device=embeddings.device,
            dtype=embeddings.dtype,
        )

        return self.dropout(embeddings + encoding)


# ============================================================
# 2. BIDIRECTIONAL ENCODER-DECODER TRANSFORMER
# ============================================================

class BidirectionalTransformer(nn.Module):
    """
    Shared Encoder-Decoder Transformer for:

        Amharic -> Afaan Oromo
        Afaan Oromo -> Amharic

    Direction is indicated by a special token in the source:

        <2om> : Amharic -> Afaan Oromo
        <2am> : Afaan Oromo -> Amharic

    Both languages share:
        - One SentencePiece vocabulary
        - One token embedding layer
        - One Transformer architecture
        - One output projection

    The output projection can share its weights with
    the token embedding layer.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        unk_id: int,
        bos_id: int,
        eos_id: int,
        direction_am_to_om_id: int,
        direction_om_to_am_id: int,
        d_model: int = config.D_MODEL,
        num_heads: int = config.NUM_HEADS,
        num_encoder_layers: int = config.NUM_ENCODER_LAYERS,
        num_decoder_layers: int = config.NUM_DECODER_LAYERS,
        feedforward_dim: int = config.DIM_FEEDFORWARD,
        dropout: float = config.DROPOUT,
        max_sequence_length: int = config.MAX_SEQUENCE_LENGTH,
        tie_output_embeddings: bool = config.TIE_OUTPUT_EMBEDDINGS,
    ) -> None:
        super().__init__()

        # ----------------------------------------------------
        # 1. Validate configuration
        # ----------------------------------------------------

        if vocab_size <= 0:
            raise ValueError(
                "vocab_size must be positive."
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be positive."
            )

        if d_model <= 0:
            raise ValueError(
                "d_model must be positive."
            )

        if d_model % 2 != 0:
            raise ValueError(
                "d_model must be even for sinusoidal positional encoding."
            )

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        if num_encoder_layers <= 0:
            raise ValueError(
                "num_encoder_layers must be positive."
            )

        if num_decoder_layers <= 0:
            raise ValueError(
                "num_decoder_layers must be positive."
            )

        if feedforward_dim <= 0:
            raise ValueError(
                "feedforward_dim must be positive."
            )

        if max_sequence_length < 2:
            raise ValueError(
                "max_sequence_length must be at least 2."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in [0.0, 1.0)."
            )

        special_ids = [
            pad_id,
            unk_id,
            bos_id,
            eos_id,
            direction_am_to_om_id,
            direction_om_to_am_id,
        ]

        if any(
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            for token_id in special_ids
        ):
            raise TypeError(
                "All special token IDs must be integers."
            )

        if len(set(special_ids)) != len(special_ids):
            raise ValueError(
                "All six special token IDs must be distinct."
            )

        if any(
            token_id < 0 or token_id >= vocab_size
            for token_id in special_ids
        ):
            raise ValueError(
                "A special token ID is outside the vocabulary."
            )

        # ----------------------------------------------------
        # 2. Store model configuration and token IDs
        # ----------------------------------------------------

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_sequence_length = max_sequence_length

        self.pad_id = pad_id
        self.unk_id = unk_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.direction_am_to_om_id = direction_am_to_om_id
        self.direction_om_to_am_id = direction_om_to_am_id

        self.tie_output_embeddings = tie_output_embeddings

        # ----------------------------------------------------
        # 3. Shared token embedding
        # ----------------------------------------------------

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )

        # ----------------------------------------------------
        # 4. Positional encodings
        # ----------------------------------------------------

        self.source_position = PositionalEncoding(
            d_model=d_model,
            dropout=dropout,
            max_length=max_sequence_length,
        )

        self.target_position = PositionalEncoding(
            d_model=d_model,
            dropout=dropout,
            max_length=max_sequence_length,
        )

        # ----------------------------------------------------
        # 5. Encoder-Decoder Transformer
        # ----------------------------------------------------

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )

        # ----------------------------------------------------
        # 6. Output projection
        # ----------------------------------------------------

        self.output_projection = nn.Linear(
            in_features=d_model,
            out_features=vocab_size,
            bias=True,
        )

        # Tie output weights to shared token embeddings.
        if tie_output_embeddings:
            self.output_projection.weight = (
                self.token_embedding.weight
            )

        # ----------------------------------------------------
        # 7. Parameter initialization
        # ----------------------------------------------------

        self._initialize_parameters()

    # ========================================================
    # PARAMETER INITIALIZATION
    # ========================================================

    def _initialize_parameters(self) -> None:
        """
        Initialize matrix parameters using Xavier uniform.

        Reset the PAD embedding to zero.
        """

        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

        with torch.no_grad():
            self.token_embedding.weight[self.pad_id].zero_()

    # ========================================================
    # TOKEN VALIDATION
    # ========================================================

    def _validate_token_ids(
        self,
        token_ids: Tensor,
        name: str,
    ) -> None:

        if token_ids.ndim != 2:
            raise ValueError(
                f"{name} must have shape "
                "(batch_size, sequence_length)."
            )

        if token_ids.dtype != torch.long:
            raise TypeError(
                f"{name} must use torch.long."
            )

        if token_ids.numel() == 0:
            raise ValueError(
                f"{name} cannot be empty."
            )

        if token_ids.size(0) == 0 or token_ids.size(1) == 0:
            raise ValueError(
                f"{name} must have non-empty batch and sequence dimensions."
            )

        if token_ids.size(1) > self.max_sequence_length:
            raise ValueError(
                f"{name} exceeds maximum sequence length "
                f"{self.max_sequence_length}."
            )

        if token_ids.min().item() < 0:
            raise ValueError(
                f"{name} contains a negative token ID."
            )

        if token_ids.max().item() >= self.vocab_size:
            raise ValueError(
                f"{name} contains an invalid token ID."
            )

    @staticmethod
    def _validate_padding_mask(
        mask: Tensor | None,
        token_ids: Tensor,
        name: str,
    ) -> None:

        if mask is None:
            return

        if mask.dtype != torch.bool:
            raise TypeError(
                f"{name} must be Boolean."
            )

        if mask.shape != token_ids.shape:
            raise ValueError(
                f"{name} must have the same shape as its token IDs."
            )

        if mask.device != token_ids.device:
            raise ValueError(
                f"{name} and token IDs must be on the same device."
            )

    # ========================================================
    # CAUSAL MASK
    # ========================================================

    @staticmethod
    def causal_mask(
        length: int,
        device: torch.device,
    ) -> Tensor:
        """
        True means attention is blocked.

        Prevents the decoder from seeing future target tokens.
        """

        if length <= 0:
            raise ValueError(
                "Causal mask length must be positive."
            )

        return torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    # ========================================================
    # ENCODER
    # ========================================================

    def encode(
        self,
        source: Tensor,
        source_padding_mask: Tensor | None = None,
    ) -> Tensor:

        self._validate_token_ids(
            source,
            "source",
        )

        self._validate_padding_mask(
            source_padding_mask,
            source,
            "source_padding_mask",
        )

        embeddings = self.token_embedding(source)

        embeddings = embeddings * math.sqrt(self.d_model)

        embeddings = self.source_position(embeddings)

        memory = self.transformer.encoder(
            src=embeddings,
            src_key_padding_mask=source_padding_mask,
        )

        return memory

    # ========================================================
    # DECODER
    # ========================================================

    def decode(
        self,
        target_input: Tensor,
        memory: Tensor,
        target_padding_mask: Tensor | None = None,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:

        self._validate_token_ids(
            target_input,
            "target_input",
        )

        self._validate_padding_mask(
            target_padding_mask,
            target_input,
            "target_padding_mask",
        )

        if memory.ndim != 3:
            raise ValueError(
                "Memory must be a three-dimensional tensor."
            )

        if memory.size(0) == 0 or memory.size(1) == 0:
            raise ValueError(
                "Memory must have non-empty batch and sequence dimensions."
            )

        if memory.size(0) != target_input.size(0):
            raise ValueError(
                "Memory and target batch sizes differ."
            )

        if memory.size(-1) != self.d_model:
            raise ValueError(
                "Memory embedding dimension is incorrect."
            )

        if memory.device != target_input.device:
            raise ValueError(
                "Memory and target must be on the same device."
            )

        if memory_padding_mask is not None:

            if memory_padding_mask.dtype != torch.bool:
                raise TypeError(
                    "Memory padding mask must be Boolean."
                )

            if memory_padding_mask.shape != memory.shape[:2]:
                raise ValueError(
                    "Memory padding mask has an incorrect shape."
                )

            if memory_padding_mask.device != memory.device:
                raise ValueError(
                    "Memory padding mask device mismatch."
                )

        embeddings = self.token_embedding(target_input)

        embeddings = embeddings * math.sqrt(self.d_model)

        embeddings = self.target_position(embeddings)

        target_mask = self.causal_mask(
            length=target_input.size(1),
            device=target_input.device,
        )

        decoded = self.transformer.decoder(
            tgt=embeddings,
            memory=memory,
            tgt_mask=target_mask,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )

        logits = self.output_projection(decoded)

        return logits

    # ========================================================
    # FORWARD PASS
    # ========================================================

    def forward(
        self,
        source: Tensor,
        target_input: Tensor,
        source_padding_mask: Tensor | None = None,
        target_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Teacher-forcing forward pass.

        Source:
            [BOS, direction token, source tokens, EOS]

        Target input:
            Target sequence without its final token.

        Returns:
            [batch_size, target_length, vocab_size]
        """

        memory = self.encode(
            source=source,
            source_padding_mask=source_padding_mask,
        )

        logits = self.decode(
            target_input=target_input,
            memory=memory,
            target_padding_mask=target_padding_mask,
            memory_padding_mask=source_padding_mask,
        )

        return logits

    # ========================================================
    # GREEDY DECODING
    # ========================================================

    @torch.inference_mode()
    def greedy_decode(
        self,
        source: Tensor,
        source_padding_mask: Tensor | None = None,
        max_length: int | None = None,
    ) -> Tensor:
        """
        Generate a translation one token at a time.

        The source already contains the correct direction token.

        Returns:
            Generated token IDs beginning with BOS.
        """

        self._validate_token_ids(
            source,
            "source",
        )

        self._validate_padding_mask(
            source_padding_mask,
            source,
            "source_padding_mask",
        )

        if max_length is None:
            max_length = self.max_sequence_length

        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length < 2
            or max_length > self.max_sequence_length
        ):
            raise ValueError(
                "max_length must be an integer between 2 "
                "and max_sequence_length."
            )

        was_training = self.training
        self.eval()

        try:

            memory = self.encode(
                source=source,
                source_padding_mask=source_padding_mask,
            )

            batch_size = source.size(0)

            generated = torch.full(
                (batch_size, 1),
                self.bos_id,
                dtype=torch.long,
                device=source.device,
            )

            finished = torch.zeros(
                batch_size,
                dtype=torch.bool,
                device=source.device,
            )

            for _ in range(max_length - 1):

                logits = self.decode(
                    target_input=generated,
                    memory=memory,
                    target_padding_mask=generated.eq(self.pad_id),
                    memory_padding_mask=source_padding_mask,
                )

                scores = logits[:, -1, :].clone()

                # Prevent generation of special tokens
                # that must not appear in translation text.

                scores[:, self.pad_id] = float("-inf")
                scores[:, self.unk_id] = float("-inf")
                scores[:, self.bos_id] = float("-inf")

                scores[:, self.direction_am_to_om_id] = float("-inf")
                scores[:, self.direction_om_to_am_id] = float("-inf")

                next_token = scores.argmax(dim=-1)

                # Keep completed sequences padded.
                next_token = torch.where(
                    finished,
                    torch.full_like(
                        next_token,
                        self.pad_id,
                    ),
                    next_token,
                )

                generated = torch.cat(
                    [
                        generated,
                        next_token.unsqueeze(1),
                    ],
                    dim=1,
                )

                finished |= next_token.eq(self.eos_id)

                if bool(finished.all()):
                    break

            return generated

        finally:
            # Restore the original training/evaluation state.
            if was_training:
                self.train()


# ============================================================
# 3. MODEL CREATION USING SENTENCEPIECE
# ============================================================

def create_model(
    tokenizer_path: Path | str | None = None,
) -> BidirectionalTransformer:
    """
    Load special-token IDs from SentencePiece and create
    the bidirectional Transformer.
    """

    import sentencepiece as spm

    # Use the supplied tokenizer path or the configured default.
    if tokenizer_path is None:
        tokenizer_path = config.TOKENIZER_MODEL

    tokenizer_path = Path(tokenizer_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer model not found: {tokenizer_path}"
        )

    # Load SentencePiece.
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(tokenizer_path)
    )

    # Verify vocabulary size.
    actual_vocab_size = tokenizer.get_piece_size()

    if actual_vocab_size != config.VOCAB_SIZE:
        raise ValueError(
            "Tokenizer vocabulary size mismatch.\n"
            f"Expected: {config.VOCAB_SIZE}\n"
            f"Actual: {actual_vocab_size}"
        )

    # Verify standard special-token IDs.
    expected_special_ids = {
        "PAD": (tokenizer.pad_id(), 0),
        "UNK": (tokenizer.unk_id(), 1),
        "BOS": (tokenizer.bos_id(), 2),
        "EOS": (tokenizer.eos_id(), 3),
    }

    for name, (actual, expected) in expected_special_ids.items():
        if actual != expected:
            raise ValueError(
                f"Invalid {name} token ID.\n"
                f"Expected: {expected}\n"
                f"Actual: {actual}"
            )

    # Read direction-token IDs.
    direction_am_to_om_id = tokenizer.piece_to_id(
        config.DIRECTION_TOKEN_AM_TO_OM
    )

    direction_om_to_am_id = tokenizer.piece_to_id(
        config.DIRECTION_TOKEN_OM_TO_AM
    )

    # Verify both direction tokens exist.
    direction_tokens = {
        config.DIRECTION_TOKEN_AM_TO_OM: direction_am_to_om_id,
        config.DIRECTION_TOKEN_OM_TO_AM: direction_om_to_am_id,
    }

    for token, token_id in direction_tokens.items():

        if (
            token_id == tokenizer.unk_id()
            or tokenizer.id_to_piece(token_id) != token
        ):
            raise ValueError(
                f"Invalid direction token: {token}"
            )

    if direction_am_to_om_id == direction_om_to_am_id:
        raise ValueError(
            "The two direction tokens must have different IDs."
        )

    # Construct the shared bidirectional Transformer.
    model = BidirectionalTransformer(
        vocab_size=actual_vocab_size,

        pad_id=tokenizer.pad_id(),
        unk_id=tokenizer.unk_id(),
        bos_id=tokenizer.bos_id(),
        eos_id=tokenizer.eos_id(),

        direction_am_to_om_id=direction_am_to_om_id,
        direction_om_to_am_id=direction_om_to_am_id,
    )

    return model



# ============================================================
# 4. SANITY TEST
# ============================================================

if __name__ == "__main__":

    from src.dataset_bidirectional import create_dataloaders

    print("=" * 65)
    print("BIDIRECTIONAL TRANSFORMER SANITY TEST")
    print("=" * 65)

    device = config.DEVICE

    print(f"Device: {device}")

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_model().to(device)

    print("\nMODEL CONFIGURATION")
    print("-" * 65)

    print(f"Vocabulary size:       {model.vocab_size:,}")
    print(f"Model dimension:       {model.d_model}")
    print(f"Encoder layers:        {config.NUM_ENCODER_LAYERS}")
    print(f"Decoder layers:        {config.NUM_DECODER_LAYERS}")
    print(f"Attention heads:       {config.NUM_HEADS}")
    print(f"Feed-forward dimension:{config.DIM_FEEDFORWARD}")
    print(f"Maximum sequence:      {config.MAX_SEQUENCE_LENGTH}")
    print(f"Tied embeddings:       {model.tie_output_embeddings}")

    print("\nSPECIAL TOKEN IDs")
    print("-" * 65)

    print(f"PAD:                   {model.pad_id}")
    print(f"UNK:                   {model.unk_id}")
    print(f"BOS:                   {model.bos_id}")
    print(f"EOS:                   {model.eos_id}")
    print(f"Amharic -> Oromo:      {model.direction_am_to_om_id}")
    print(f"Oromo -> Amharic:      {model.direction_om_to_am_id}")

    # --------------------------------------------------------
    # Create a training batch
    # --------------------------------------------------------

    train_loader, _, _ = create_dataloaders()

    batch = next(iter(train_loader))
    batch = batch.to(device)

    # Teacher-forcing input and expected labels are shifted.
    target_input = batch.target[:, :-1]

    target_padding_mask = (
        batch.target_padding_mask[:, :-1]
    )

    # --------------------------------------------------------
    # Forward-pass test
    # --------------------------------------------------------

    model.eval()

    with torch.inference_mode():

        logits = model(
            source=batch.source,
            target_input=target_input,
            source_padding_mask=batch.source_padding_mask,
            target_padding_mask=target_padding_mask,
        )

    expected_shape = (
        batch.source.size(0),
        target_input.size(1),
        model.vocab_size,
    )

    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"Expected logits shape {expected_shape}, "
            f"received {tuple(logits.shape)}."
        )

    if not torch.isfinite(logits).all():
        raise RuntimeError(
            "Model produced non-finite logits."
        )

    # --------------------------------------------------------
    # Greedy-generation test
    # --------------------------------------------------------

    generated = model.greedy_decode(
        source=batch.source[:2],
        source_padding_mask=batch.source_padding_mask[:2],
        max_length=16,
    )

    if generated.ndim != 2:
        raise RuntimeError(
            "Generated output must be a two-dimensional tensor."
        )

    if generated.size(0) != 2:
        raise RuntimeError(
            "Generated output batch size is incorrect."
        )

    if generated.size(1) > 16:
        raise RuntimeError(
            "Generated sequence exceeds requested maximum length."
        )

    if not torch.all(generated[:, 0] == model.bos_id):
        raise RuntimeError(
            "Generated sequences must begin with BOS."
        )

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # --------------------------------------------------------
    # Verify tied embeddings
    # --------------------------------------------------------

    if model.tie_output_embeddings:

        if (
            model.output_projection.weight
            is not model.token_embedding.weight
        ):
            raise RuntimeError(
                "Output projection and token embeddings are not tied."
            )

        print("\nShared embedding/output weights: VERIFIED")

    # --------------------------------------------------------
    # Verify PAD embedding
    # --------------------------------------------------------

    pad_embedding = model.token_embedding.weight[
        model.pad_id
    ]

    if not torch.all(pad_embedding == 0):
        raise RuntimeError(
            "PAD embedding is not initialized to zero."
        )

    print("PAD embedding initialized to zero: VERIFIED")

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\nFORWARD-PASS RESULTS")
    print("-" * 65)

    print(f"Source shape:          {tuple(batch.source.shape)}")
    print(f"Target shape:          {tuple(batch.target.shape)}")
    print(f"Decoder input shape:   {tuple(target_input.shape)}")
    print(f"Logits shape:          {tuple(logits.shape)}")
    print(f"Generated IDs shape:   {tuple(generated.shape)}")
    print(f"Trainable parameters:  {parameter_count:,}")

    print("\n" + "=" * 65)
    print("BIDIRECTIONAL TRANSFORMER TEST PASSED")
    print("=" * 65)
