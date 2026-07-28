(define (problem problem_name)
       (:domain domain_name)
       (:objects
			purple_block robot yellow_block blue_block green_block table orange_block
			red_block
       )
       (:init
			(on red_block green_block)
			(on_table blue_block table)
			(table table)
			(on purple_block orange_block)
			(on green_block purple_block)
			(on yellow_block red_block)
			(clear yellow_block)
			(on orange_block blue_block)
			(hand_free robot)
       )
       (:goal
            (and (on purple_block orange_block) (on orange_block blue_block) (on blue_block green_block) (on green_block yellow_block) (on yellow_block red_block) (on_table red_block table) (clear purple_block))
       )
)
