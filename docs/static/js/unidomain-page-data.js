const UNIDOMAIN_ASSET_BASE = "https://roboticsjtu.github.io/UniDomain-Assets";
const UNIDOMAIN_IMAGE_BASE = `${UNIDOMAIN_ASSET_BASE}/images`;
const UNIDOMAIN_VIDEO_BASE = `${UNIDOMAIN_ASSET_BASE}/videos`;

function unidomainImage(filename) {
  return `${UNIDOMAIN_IMAGE_BASE}/${filename}`;
}

function unidomainVideo(filename) {
  return `${UNIDOMAIN_VIDEO_BASE}/${filename}`;
}

const ACTION_DATA = [

      {
        label: "View 1",
        image: unidomainImage("action_type_distribution_1.png"),
        caption: "Unified Domain · View 1"
      },
      {
        label: "View 2",
        image: unidomainImage("action_type_distribution_2.png"),
        caption: "Unified Domain · View 2"
      },
      {
        label: "View 3",
        image: unidomainImage("action_type_distribution_3.png"),
        caption: "Unified Domain · View 3"
      },
      {
        label: "View 4",
        image: unidomainImage("action_type_distribution_4.png"),
        caption: "Unified Domain · View 4"
      }
];

const TASK_DEMOS = [

      {
        label: "Desktop Cleanup",
        image: unidomainImage("desktop_cleanup.jpg"),
        instruction: "Move the corn from the pot into the orange bowl, wipe the table with the towel in the drawer and put it back to the closed drawer.",
        problem: `(define (problem desktop_cleanup)
  (:domain meta_domain)
  (:objects
    robot pot towel corn lid yellow_drawer table rack orange_bowl
  )
  (:init
    (clear lid)
    (table table)
    (hand_free robot)
    (on_rack orange_bowl rack)
    (clear orange_bowl)
    (lid lid)
    (on_table pot table)
    (rack rack)
    (in_drawer towel yellow_drawer)
    (drawer yellow_drawer)
    (pot pot)
    (can_wipe_table towel)
    (on lid pot)
    (in_pot corn pot)
    (on_table rack table)
    (bowl orange_bowl)
  )
  (:goal
    (and
      (in_bowl corn orange_bowl)
      (wiped table)
      (in_drawer towel yellow_drawer)
      (not (is_open yellow_drawer))
    )
  )
)`,
        plan: `(remove_lid robot lid pot)
(pick_from_rack robot orange_bowl rack)
(place_on_table robot orange_bowl table)
(pick_from_pot robot corn pot)
(put_in_bowl robot corn orange_bowl table)
(open_drawer robot yellow_drawer)
(pick_from_drawer robot towel yellow_drawer)
(wipe_table robot towel table)
(place_in_drawer robot towel yellow_drawer)
(close_drawer robot yellow_drawer)`
      },
      {
        label: "Stack Blocks",
        image: unidomainImage("stack_blocks.png"),
        instruction: "Stack the red, orange, yellow and green blocks together, and stack blocks 1, 2, 3 and 4 together, each in order from top to bottom.",
        problem: `(define (problem stack_blocks)
  (:domain meta_domain)
  (:objects
    robot green_block orange_block block_1 block_3 table yellow_block red_block
    block_4 block_2
  )
  (:init
    (on yellow_block green_block)
    (on_table block_2 table)
    (on block_1 red_block)
    (clear block_1)
    (on block_3 block_4)
    (clear block_3)
    (on red_block block_2)
    (table table)
    (on_table green_block table)
    (on_table block_4 table)
    (hand_free robot)
    (clear orange_block)
    (on orange_block yellow_block)
  )
  (:goal
    (and
      (on red_block orange_block)
      (on orange_block yellow_block)
      (on yellow_block green_block)
      (on block_1 block_2)
      (on block_2 block_3)
      (on block_3 block_4)
    )
  )
)`,
        plan: `(unstack robot block_1 red_block)
(place_on_table robot block_1 table)
(unstack robot red_block block_2)
(stack robot red_block orange_block)
(pick_from_table robot block_2 table)
(stack robot block_2 block_3)
(pick_from_table robot block_1 table)
(stack robot block_1 block_2)`
      },
      {
        label: "Transfer Food",
        image: unidomainImage("transfer_food.png"),
        instruction: "Move the corn from the bowl on the plate and move the egg into the orange bowl.",
        problem: `(define (problem transfer_food)
  (:domain meta_domain)
  (:objects
    table bowl_corn bowl_egg plate rack orange_bowl robot corn egg
  )
  (:init
    (on_rack plate rack)
    (table table)
    (on_table bowl_corn table)
    (clear corn)
    (bowl orange_bowl)
    (bowl bowl_egg)
    (on_table bowl_egg table)
    (clear egg)
    (on_rack orange_bowl rack)
    (in_bowl egg bowl_egg)
    (rack rack)
    (plate plate)
    (bowl bowl_corn)
    (in_bowl corn bowl_corn)
    (clear orange_bowl)
    (clear plate)
    (hand_free robot)
    (on_table rack table)
  )
  (:goal
    (and (on_plate corn plate) (in_bowl egg orange_bowl))
  )
)`,
        plan: `(pick_from_rack robot orange_bowl rack)
(place_on_table robot orange_bowl table)
(pick_from_bowl robot egg bowl_egg)
(put_in_bowl robot egg orange_bowl table)
(pick_from_rack robot plate rack)
(place_on_table robot plate table)
(pick_from_bowl robot corn bowl_corn)
(put_on_plate robot corn plate table)`
      },
      {
        label: "Drawer & Books",
        image: unidomainImage("drawer_books.png"),
        instruction: "There is a tissue in the yellow drawer. Put it on the table and put the white book on the blue book.",
        problem: `(define (problem drawer_books)
    (:domain meta_domain)
    (:objects
        blue_book tissue robot table white_book yellow_drawer rack
    )
    (:init
        (on_table white_book table)
        (table table)
        (rack rack)
        (drawer yellow_drawer)
        (hand_free robot)
        (in_drawer tissue yellow_drawer)
        (on_rack blue_book rack)
        (on_rack white_book rack)
    )
    (:goal
        (and
            (on_table tissue table)
            (on white_book blue_book)
            (on_table blue_book table)
        )
    )
)`,
        plan: `(open_drawer robot yellow_drawer)
(pick_from_drawer robot tissue yellow_drawer)
(place_on_table robot tissue table)
(pick_from_rack robot blue_book rack)
(place_on_table robot blue_book table)
(pick_from_rack robot white_book rack)
(stack robot white_book blue_book)`
      },
      {
        label: "Bowls & Drawer",
        image: unidomainImage("bowls_drawers.png"),
        instruction: "Stack all bowls on the table (from top to bottom): blue, orange. Put all blocks in the yellow drawer.",
        problem: `(define (problem bowls_drawers)
    (:domain meta_domain)
    (:objects
        yellow_bowl yellow_drawer rack orange_bowl red_block plate table robot tan_block blue_bowl
    )
    (:init
        (on_rack orange_bowl rack)
        (on_rack blue_bowl rack)
        (plate plate)
        (table table)
        (drawer yellow_drawer)
        (on yellow_bowl plate)
        (hand_free robot)
        (on_table plate table)
        (rack rack)
        (clear red_block)
        (on red_block tan_block)
        (on_table tan_block table)
        (bowl blue_bowl)
        (clear yellow_bowl)
        (bowl orange_bowl)
        (bowl yellow_bowl)
    )
    (:goal
        (and
            (on blue_bowl orange_bowl)
            (on_table orange_bowl table)
            (in_drawer red_block yellow_drawer)
            (in_drawer tan_block yellow_drawer)
        )
    )
)`,
        plan: `(open_drawer robot yellow_drawer)
(pick_from_rack robot orange_bowl rack)
(place_on_table robot orange_bowl table)
(pick_from_rack robot blue_bowl rack)
(stack robot blue_bowl orange_bowl)
(unstack robot red_block tan_block)
(place_in_drawer robot red_block yellow_drawer)
(pick_from_table robot tan_block table)
(place_in_drawer robot tan_block yellow_drawer)`
      }
];

const SUPPLEMENT_DATA = [

      {
        label: "Success Rate",
        image: unidomainImage("specific_baseline_comparison_SR.png"),
        caption: "Success Rate breakdown"
      },
      {
        label: "Success Weighted by Path Length",
        image: unidomainImage("specific_baseline_comparison_SPL.png"),
        caption: "SPL breakdown"
      },
      {
        label: "Optimality Rate (K = 2)",
        image: unidomainImage("specific_baseline_comparison_OR_K=2.png"),
        caption: "Optimality breakdown (K = 2)"
      },
      {
        label: "Optimality Rate (K = 1)",
        image: unidomainImage("specific_baseline_comparison_OR_K=1.png"),
        caption: "Optimality breakdown (K = 1)"
      },
      {
        label: "Optimality Rate (K = 0)",
        image: unidomainImage("specific_baseline_comparison_OR_K=0.png"),
        caption: "Optimality breakdown (K = 0)"
      }
];

const GRAPH_VIEW_DESCRIPTIONS = {
  unified: {
    primary: "<b>Unified Domain (10% Sample)</b>: A sampled view of the full graph, showing the scale and connectivity learned from demonstrations.",
    secondary: ""
  },
  meta: {
    primary: "<b>Meta Domain (Planning Domain)</b>: A compact graph fused from relevant pieces of the unified domain for efficient planning.",
    secondary: ""
  }
};
