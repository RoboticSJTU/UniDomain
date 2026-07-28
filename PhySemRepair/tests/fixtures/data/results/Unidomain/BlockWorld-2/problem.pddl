(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot block4 block6 block7 block2 table block5 block8 block1
       )
       (:init
			(on block5 block7)
			(on block6 block8)
			(clear block1)
			(on block8 block2)
			(on block2 block4)
			(on_table block3 table)
			(table table)
			(on block1 block5)
			(on block7 block6)
			(on block4 block3)
			(hand_free robot)
       )
       (:goal
            (and (on block1 block2) (on block2 block3) (on block3 block4) (on block4 block5) (on block5 block6) (on block6 block7) (on block7 block8) (on_table block8 table) (clear block1))
       )
)
