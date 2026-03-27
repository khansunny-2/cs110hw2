#include "llm_memory.h"

#include <stdlib.h>
#include <string.h>

//
static Sequence *sequence_from_node(struct list_node *node)
{
	return (Sequence *)((char *)node - offsetof(Sequence, node));
}

//
static void list_append_tail(struct list_node *head, struct list_node *node)
{
	node->prev = head->prev;
	node->next = head;
	head->prev->next = node;
	head->prev = node;
}

//
static void list_detach(struct list_node *node)
{
	node->prev->next = node->next;
	node->next->prev = node->prev;
	node->prev = NULL;
	node->next = NULL;
}

//
static Sequence *find_sequence(LLMEngine *engine, int seq_id)
{
	struct list_node *cur = engine->active_seqs.next;

	while (cur != &engine->active_seqs) {
		Sequence *seq = sequence_from_node(cur);

		if (seq->seq_id == seq_id) {
			return seq;
		}
		cur = cur->next;
	}

	return NULL;
}

//
static int allocate_first_fit_block(LLMEngine *engine)
{
	int block_id;

	for (block_id = 0; block_id < engine->total_local_blocks; ++block_id) {
		if (engine->ref_count[block_id] == 0) {
			return block_id;
		}
	}

	return -1;
}

//
static int *block_base(LLMEngine *engine, int block_id)
{
	return (int *)((char *)engine->pool_base_ptr + ((size_t)block_id * BLOCK_SIZE));
}

//
static void cleanup_sequence_storage(LLMEngine *engine, Sequence *seq, int release_blocks)
{
	int i;

	if (seq == NULL) {
		return;
	}

	if (seq->block_table != NULL) {
		for (i = 0; i < L1_PT_SIZE; ++i) {
			if (seq->block_table[i] != NULL) {
				if (release_blocks && engine != NULL) {
					int j;

					for (j = 0; j < L2_PT_SIZE; ++j) {
						int block_id = seq->block_table[i][j];

						if (block_id != -1) {
							engine->ref_count[block_id]--;
							if (engine->ref_count[block_id] == 0) {
								engine->free_local_blocks++;
							}
						}
					}
				}
				free(seq->block_table[i]);
			}
		}
		free(seq->block_table);
	}

	free(seq);
}

//
LLMEngine *llm_init(void *pool_addr, size_t pool_size)
{
	LLMEngine *engine;
	int total_blocks;

	if (pool_addr == NULL || pool_size < BLOCK_SIZE) {
		return NULL;
	}

	total_blocks = (int)(pool_size / BLOCK_SIZE);
	engine = malloc(sizeof(*engine));
	if (engine == NULL) {
		return NULL;
	}

	engine->ref_count = calloc((size_t)total_blocks, sizeof(int));
	if (engine->ref_count == NULL) {
		free(engine);
		return NULL;
	}

	engine->pool_base_ptr = pool_addr;
	engine->total_local_blocks = total_blocks;
	engine->free_local_blocks = total_blocks;
	engine->active_seqs.prev = &engine->active_seqs;
	engine->active_seqs.next = &engine->active_seqs;

	return engine;
}

//
Sequence *create_sequence(LLMEngine *engine, int seq_id, int initial_kv_len)
{
	Sequence *seq;
	int required_blocks;
	int logical_block;

	if (engine == NULL) {
		return NULL;
	}

	if (initial_kv_len <= 0) {
		return NULL;
	}

	if (find_sequence(engine, seq_id) != NULL) {
		return NULL;
	}

	required_blocks = (initial_kv_len + KV_PER_BLOCK - 1) / KV_PER_BLOCK;
	if (required_blocks > MAX_LOGICAL_BLOCKS ||
	    required_blocks > engine->free_local_blocks) {
		return NULL;
	}

	seq = malloc(sizeof(*seq));
	if (seq == NULL) {
		return NULL;
	}

	seq->block_table = malloc(sizeof(int *) * L1_PT_SIZE);
	if (seq->block_table == NULL) {
		free(seq);
		return NULL;
	}

	for (logical_block = 0; logical_block < L1_PT_SIZE; ++logical_block) {
		seq->block_table[logical_block] = NULL;
	}

	seq->seq_id = seq_id;
	seq->kv_count = initial_kv_len;
	seq->node.prev = NULL;
	seq->node.next = NULL;

	for (logical_block = 0; logical_block < required_blocks; ++logical_block) {
		int l1_idx = logical_block / L2_PT_SIZE;
		int l2_idx = logical_block % L2_PT_SIZE;
		int block_id;

		if (seq->block_table[l1_idx] == NULL) {
			int *l2_table = malloc(sizeof(int) * L2_PT_SIZE);
			int j;

			if (l2_table == NULL) {
				cleanup_sequence_storage(engine, seq, 1);
				return NULL;
			}

			for (j = 0; j < L2_PT_SIZE; ++j) {
				l2_table[j] = -1;
			}
			seq->block_table[l1_idx] = l2_table;
		}

		block_id = allocate_first_fit_block(engine);
		if (block_id < 0) {
			cleanup_sequence_storage(engine, seq, 1);
			return NULL;
		}

		seq->block_table[l1_idx][l2_idx] = block_id;
		engine->ref_count[block_id] = 1;
		engine->free_local_blocks--;
	}

	list_append_tail(&engine->active_seqs, &seq->node);
	return seq;
}

//
int append_kv(LLMEngine *engine, int seq_id, int kv_data)
{
	Sequence *seq;
	int logical_idx;
	int offset;
	int l1_idx;
	int l2_idx;
	int requires_new_block;
	int block_id;

	if (engine == NULL) {
		return -1;
	}

	seq = find_sequence(engine, seq_id);
	if (seq == NULL) {
		return -1;
	}

	logical_idx = seq->kv_count / KV_PER_BLOCK;
	offset = seq->kv_count % KV_PER_BLOCK;
	if (logical_idx >= MAX_LOGICAL_BLOCKS) {
		return -1;
	}

	l1_idx = logical_idx / L2_PT_SIZE;
	l2_idx = logical_idx % L2_PT_SIZE;
	block_id = -1;

	if (seq->block_table[l1_idx] != NULL) {
		block_id = seq->block_table[l1_idx][l2_idx];
	}

	requires_new_block = 0;
	if (block_id == -1) {
		requires_new_block = 1;
	} else if (engine->ref_count[block_id] > 1) {
		requires_new_block = 1;
	}

	if (requires_new_block && engine->free_local_blocks == 0) {
		return -1;
	}

	if (seq->block_table[l1_idx] == NULL) {
		int *l2_table = malloc(sizeof(int) * L2_PT_SIZE);
		int j;

		if (l2_table == NULL) {
			return -1;
		}

		for (j = 0; j < L2_PT_SIZE; ++j) {
			l2_table[j] = -1;
		}
		seq->block_table[l1_idx] = l2_table;
		block_id = -1;
	}

	if (seq->block_table[l1_idx][l2_idx] == -1) {
		int new_block_id = allocate_first_fit_block(engine);

		if (new_block_id < 0) {
			return -1;
		}

		seq->block_table[l1_idx][l2_idx] = new_block_id;
		engine->ref_count[new_block_id] = 1;
		engine->free_local_blocks--;
		block_id = new_block_id;
	} else {
		block_id = seq->block_table[l1_idx][l2_idx];
		if (engine->ref_count[block_id] > 1) {
			int new_block_id = allocate_first_fit_block(engine);
			int *old_block_ptr;
			int *new_block_ptr;

			if (new_block_id < 0) {
				return -1;
			}

			old_block_ptr = block_base(engine, block_id);
			new_block_ptr = block_base(engine, new_block_id);
			memcpy(new_block_ptr, old_block_ptr, BLOCK_SIZE);

			engine->ref_count[block_id]--;
			engine->ref_count[new_block_id] = 1;
			engine->free_local_blocks--;
			seq->block_table[l1_idx][l2_idx] = new_block_id;
			block_id = new_block_id;
		}
	}

	block_base(engine, block_id)[offset] = kv_data;
	seq->kv_count++;
	return 0;
}

//
Sequence *fork_sequence(LLMEngine *engine, int parent_seq_id, int new_seq_id)
{
	Sequence *parent;
	Sequence *child;
	int i;

	if (engine == NULL) {
		return NULL;
	}

	parent = find_sequence(engine, parent_seq_id);
	if (parent == NULL) {
		return NULL;
	}

	if (find_sequence(engine, new_seq_id) != NULL) {
		return NULL;
	}

	child = malloc(sizeof(*child));
	if (child == NULL) {
		return NULL;
	}

	child->block_table = malloc(sizeof(int *) * L1_PT_SIZE);
	if (child->block_table == NULL) {
		free(child);
		return NULL;
	}

	for (i = 0; i < L1_PT_SIZE; ++i) {
		child->block_table[i] = NULL;
	}

	child->seq_id = new_seq_id;
	child->kv_count = parent->kv_count;
	child->node.prev = NULL;
	child->node.next = NULL;

	for (i = 0; i < L1_PT_SIZE; ++i) {
		if (parent->block_table[i] != NULL) {
			int *l2_table = malloc(sizeof(int) * L2_PT_SIZE);
			int j;

			if (l2_table == NULL) {
				cleanup_sequence_storage(engine, child, 1);
				return NULL;
			}

			for (j = 0; j < L2_PT_SIZE; ++j) {
				l2_table[j] = -1;
			}

			for (j = 0; j < L2_PT_SIZE; ++j) {
				int block_id = parent->block_table[i][j];

				l2_table[j] = block_id;
				if (block_id != -1) {
					engine->ref_count[block_id]++;
				}
			}

			child->block_table[i] = l2_table;
		}
	}

	list_append_tail(&engine->active_seqs, &child->node);
	return child;
}

//
int free_sequence(LLMEngine *engine, int seq_id)
{
	Sequence *seq;
	int i;

	if (engine == NULL) {
		return -1;
	}

	seq = find_sequence(engine, seq_id);
	if (seq == NULL) {
		return -1;
	}

	list_detach(&seq->node);

	for (i = 0; i < L1_PT_SIZE; ++i) {
		if (seq->block_table[i] != NULL) {
			int j;

			for (j = 0; j < L2_PT_SIZE; ++j) {
				int block_id = seq->block_table[i][j];

				if (block_id != -1) {
					engine->ref_count[block_id]--;
					if (engine->ref_count[block_id] == 0) {
						engine->free_local_blocks++;
					}
				}
			}

			free(seq->block_table[i]);
		}
	}

	free(seq->block_table);
	free(seq);
	return 0;
}

//
int llm_destroy(LLMEngine *engine)
{
	if (engine == NULL) {
		return -1;
	}

	while (engine->active_seqs.next != &engine->active_seqs) {
		Sequence *seq = sequence_from_node(engine->active_seqs.next);

		free_sequence(engine, seq->seq_id);
	}

	free(engine->ref_count);
	free(engine);
	return 0;
}
